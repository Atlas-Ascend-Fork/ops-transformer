/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file vf_process_vec6_kl_loss_grad_arch92.h
 * \brief
 */
#ifndef VF_PROCESS_VEC6_KL_LOSS_GRAD_ARCH92_H
#define VF_PROCESS_VEC6_KL_LOSS_GRAD_ARCH92_H

#include "kernel_tensor.h"
#include "vf_reduce_sum_kl_loss_grad_arch92.h"
#include "vf_process_vec1_kl_loss_grad_arch92.h"

namespace AscendC {
using namespace Reg;
constexpr static AscendC::Reg::CastTrait castTraitZero = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

template <typename Output>
__simd_vf__ inline void ShortPrefixGrad(__ubuf__ float* slots, __ubuf__ Output* grad, __ubuf__ float* dw,
                                        __ubuf__ float* relu, __ubuf__ float* weights, __ubuf__ float* target,
                                        __ubuf__ float* sumTarget, __ubuf__ uint32_t* indices, uint32_t count)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg castMask = CreateMask<Output, MaskPattern::ALL>();
    uint32_t lanes = count;
    MaskReg valid = UpdateMask<float>(lanes);
    lanes = 64;
    MaskReg storeMask = UpdateMask<uint16_t>(lanes);
    RegTensor<float> zero, scores, low;
    Duplicate(zero, 0.0f);
    Duplicate(scores, 0.0f);
    Duplicate(low, -3.4028234663852886e38f);
    for (uint16_t head = 0; head < 64; ++head) {
        RegTensor<float> x, w, term;
        LoadAlign(x, relu + head * 128);
        LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, weights + head);
        Select(x, x, zero, valid);
        Mul(term, x, w, all);
        Add(scores, scores, term, all);
    }
    RegTensor<uint32_t> order;
    RegTensor<float> z, maximum, maxLane, ex, sum, denominator, sm;
    LoadAlign(order, indices);
    RegTensor<uint32_t> safeOrder, first;
    Duplicate(first, uint32_t(0));
    Select(safeOrder, order, first, valid);
    Gather<float, uint32_t>(z, scores, safeOrder);
    Select(z, z, low, valid);
    Reduce<Reg::ReduceType::MAX, float, float, Reg::MaskMergeMode::ZEROING>(maxLane, z, all);
    Duplicate(maximum, maxLane, all);
    ExpSub(ex, z, maximum, all);
    Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(sum, ex, all);
    Duplicate(denominator, sum, all);
    Div(sm, ex, denominator, all);
    StoreAlign(slots, sm, all);
    // Retain the physical logits. Use the same maximum and slot-order denominator as the output.
    RegTensor<float> physical, targetMass, expected, g;
    ExpSub(physical, scores, maximum, all);
    Div(physical, physical, denominator, all);
    LoadAlign(expected, target);
    LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(targetMass, sumTarget);
    Mul(g, physical, targetMass, all);
    Sub(g, g, expected, all);
    Select(g, g, zero, valid);
    UnalignRegForStore buffered;
    for (uint16_t head = 0; head < 64; ++head) {
        RegTensor<float> x, w, weighted, total, dx;
        LoadAlign(x, relu + head * 128);
        Select(x, x, zero, valid);
        LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, weights + head);
        Mul(weighted, g, x, all);
        Add(weighted, weighted, zero, all);
        Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(total, weighted, all);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(dw, total, buffered, 1);
        Mul(dx, g, w, all);
        MaskReg positive;
        Compare<float, AscendC::CMPMODE::GT>(positive, x, zero, valid);
        Select(dx, dx, zero, positive);
        RegTensor<Output> packed, even, odd;
        Cast<Output, float, castTraitZero>(packed, dx, castMask);
        DeInterleave(even, odd, packed, packed);
        StoreAlign<Output, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(grad, even, 64, 1,
                                                                                                   storeMask);
    }
    StoreUnAlignPost<float, Reg::PostLiteral::POST_MODE_UPDATE>(dw, buffered, 0);
}

template <typename Output>
__simd_vf__ inline void ShortDirectGrad(__ubuf__ float* slotsOut, __ubuf__ Output* gradOut, __ubuf__ float* dwOut,
                                        __ubuf__ float* mmRes, __ubuf__ float* weights, __ubuf__ float* target,
                                        uint32_t heads, uint32_t validKeys, uint32_t kSize)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg castMask = CreateMask<Output, MaskPattern::ALL>();
    MaskReg accMask = CreateMask<float, MaskPattern::VL1>();
    uint32_t validCnt = validKeys;
    MaskReg valid = UpdateMask<float>(validCnt);
    uint32_t kCnt = kSize;
    MaskReg kMask = UpdateMask<float>(kCnt);
    uint32_t storeLanes = (validKeys + 15U) & ~15U;
    MaskReg storeMask = UpdateMask<uint16_t>(storeLanes);

    RegTensor<float> zero, scores, minVal;
    Duplicate(zero, 0.0f);
    Duplicate(scores, 0.0f);
    Duplicate(minVal, -3.4028234663852886e38f);

    for (uint16_t h = 0; h < heads; ++h) {
        RegTensor<float> w, val, masked, prod;
        LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, weights + h);
        LoadAlign(val, mmRes + h * 128);
        Select(masked, val, zero, valid);
        Max(masked, masked, zero, all);
        Mul(prod, masked, w, all);
        Add(scores, scores, prod, all);
    }

    RegTensor<float> z, maxLane, vMax, ex, sumLane, vSum, sm;
    if (validKeys < 64U) {
        Select(z, scores, minVal, valid);
    } else {
        Reg::Move(z, scores, all);
    }
    Reduce<Reg::ReduceType::MAX, float, float, Reg::MaskMergeMode::ZEROING>(maxLane, z, all);
    Duplicate(vMax, maxLane, all);
    ExpSub(ex, z, vMax, all);
    Add(ex, ex, zero, all);
    Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(sumLane, ex, all);
    Duplicate(vSum, sumLane, all);
    Div(sm, ex, vSum, all);
    StoreAlign(slotsOut, sm, all);

    RegTensor<float> tgt, tRed, tAcc, tSum, tgtValid, predValid, keyGrad;
    LoadAlign(tgt, target);
    Duplicate(tAcc, 0.0f);
    Reduce<Reg::ReduceType::SUM>(tRed, tgt, kMask);
    Add(tAcc, tAcc, tRed, accMask);
    Duplicate(tSum, tAcc, all);

    if (validKeys < 64U) {
        Select(tgtValid, tgt, zero, valid);
        Select(predValid, sm, zero, valid);
    } else {
        Reg::Move(tgtValid, tgt, all);
        Reg::Move(predValid, sm, all);
    }
    Mul(predValid, predValid, tSum, all);
    Sub(keyGrad, predValid, tgtValid, all);

    UnalignRegForStore dwStore;
    for (uint16_t h = 0; h < heads; ++h) {
        RegTensor<float> relu, w, weightedGrad, reluGrad, dw;
        LoadAlign(relu, mmRes + h * 128);
        if (validKeys < 64U) {
            Select(relu, relu, zero, valid);
        }
        LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, weights + h);
        Mul(weightedGrad, keyGrad, relu, all);
        Add(weightedGrad, weightedGrad, zero, all);
        Mul(reluGrad, keyGrad, w, all);
        MaskReg positive;
        Compare<float, AscendC::CMPMODE::GT>(positive, relu, zero, valid);
        Select(reluGrad, reluGrad, zero, positive);
        RegTensor<Output> packed, even, odd;
        Cast<Output, float, castTraitZero>(packed, reluGrad, castMask);
        DeInterleave(even, odd, packed, packed);
        StoreAlign<Output, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(gradOut, even, heads,
                                                                                                   1, storeMask);

        Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(dw, weightedGrad, all);
        Add(dw, dw, zero, all);
        StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(dwOut, dw, dwStore, 1);
    }
    StoreUnAlignPost<float, Reg::PostLiteral::POST_MODE_UPDATE>(dwOut, dwStore, 0);
}

template <typename T, typename INPUT_T, bool isAlign, bool SplitPeak = false>
__simd_vf__ inline void ProcessVec6BasicVF(__ubuf__ INPUT_T* dstUb, __ubuf__ T* dwUb, __ubuf__ T* srcUb,
                                           __ubuf__ T* softmaxReduceSumUb, __ubuf__ T* weightUb,
                                           __ubuf__ T* reduceSumUb, __ubuf__ T* reluUb, uint32_t regCnt,
                                           uint32_t tailSize, uint32_t nIndexSize, uint32_t nBaseSize,
                                           uint32_t repeatSize, uint32_t blockStride, __ubuf__ int32_t* pairTags,
                                           int32_t peakLane = -1)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg castMask = CreateMask<INPUT_T, MaskPattern::ALL>();
    MaskReg active = all;
    if constexpr (!isAlign) {
        active = UpdateMask<float>(tailSize);
    }
    MaskReg storeMask = UpdateMask<uint16_t>(repeatSize);
    RegTensor<float> zero, target, prediction, targetSum, keyGrad;
    Duplicate(zero, 0.0f);
    LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(targetSum, softmaxReduceSumUb);
    LoadAlign(target, srcUb + regCnt * floatRepSize);
    LoadAlign(prediction, reduceSumUb + regCnt * floatRepSize);
    if constexpr (!isAlign) {
        Select(target, target, zero, active);
        Select(prediction, prediction, zero, active);
    }
    Mul(prediction, prediction, targetSum, all);
    Sub(keyGrad, prediction, target, all);
    if constexpr (isAlign) {
        if (pairTags != nullptr) {
            RegTensor<float> ordered;
            PermuteKeyPairValues(ordered, keyGrad, pairTags + regCnt * floatRepSize, all);
            Reg::Move(keyGrad, ordered, all);
        }
    }

    // Every head uses the same key gradient. Keep it in a register throughout the head loop.
    MaskReg otherKeys = all;
    MaskReg peakKey;
    if constexpr (SplitPeak) {
        RegTensor<int32_t> lanes;
        Arange<int32_t>(lanes, int32_t(0));
        CompareScalar<int32_t, CMPMODE::EQ>(peakKey, lanes, peakLane, all);
        Reg::Not(otherKeys, peakKey, all);
    }
    UnalignRegForStore dwStore;
    for (uint16_t i = 0; i < nIndexSize; ++i) {
        RegTensor<float> relu, weight, weightedGrad, reluGrad, dw;
        LoadAlign(relu, reluUb + i * nBaseSize + regCnt * floatRepSize);
        if constexpr (!isAlign) {
            Select(relu, relu, zero, active);
        }
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(weight, weightUb + i);
        Mul(weightedGrad, keyGrad, relu, all);
        Add(weightedGrad, weightedGrad, zero, all);
        Mul(reluGrad, keyGrad, weight, all);
        MaskReg positive;
        Compare<T, AscendC::CMPMODE::GT>(positive, relu, zero, active);
        Select(reluGrad, reluGrad, zero, positive);
        RegTensor<INPUT_T> packed, even, odd;
        Cast<INPUT_T, float, castTraitZero>(packed, reluGrad, castMask);
        DeInterleave(even, odd, packed, packed);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            dstUb, even, blockStride, 1, storeMask);

        Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(dw, weightedGrad, otherKeys);
        if constexpr (SplitPeak) {
            // In a fully active segment similar ReLUs can cancel. Keep its original reduction order.
            RegTensor<float> peakDw, original, clipped;
            MaskReg hasClipped;
            CompareScalar<T, CMPMODE::EQ>(hasClipped, relu, 0.0f, active);
            Duplicate(clipped, 1.0f);
            Select(clipped, clipped, zero, hasClipped);
            Reduce<Reg::ReduceType::MAX>(clipped, clipped, all);
            CompareScalar<T, CMPMODE::GT>(hasClipped, clipped, 0.0f, all);
            Reduce<Reg::ReduceType::SUM>(original, weightedGrad, all);
            Reduce<Reg::ReduceType::SUM, float, float, Reg::MaskMergeMode::ZEROING>(peakDw, weightedGrad, peakKey);
            Add(dw, dw, peakDw, all);
            Select(dw, dw, original, hasClipped);
        }
        RegTensor<float> accumulated;
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(accumulated, dwUb);
        Add(accumulated, dw, accumulated, all);
        StoreUnAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwUb, accumulated, dwStore, 1);
    }
    StoreUnAlignPost<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwUb, dwStore, 0);
}

template <typename T, typename INPUT_T, bool isAlign>
__simd_vf__ inline void ProcessVec6CompensatedVF(__ubuf__ INPUT_T* dstUb, __ubuf__ T* dwUb, __ubuf__ T* srcUb,
                                                 __ubuf__ T* softmaxReduceSumUb, __ubuf__ T* weightUb,
                                                 __ubuf__ T* reduceSumUb, __ubuf__ T* reluUb, uint32_t regCnt,
                                                 uint32_t tailSize, uint32_t nIndexSize, uint32_t nBaseSize,
                                                 uint32_t repeatSize, uint32_t blockStride, __ubuf__ float* dwLowIn,
                                                 uint32_t gradPlaneKeys)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg castMask = CreateMask<INPUT_T, MaskPattern::ALL>();
    MaskReg active = all;
    if constexpr (!isAlign) {
        active = UpdateMask<float>(tailSize);
    }
    MaskReg storeMask = UpdateMask<uint16_t>(repeatSize);
    RegTensor<float> zero, target, prediction, targetSum, keyGrad;
    Duplicate(zero, 0.0f);
    LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(targetSum, softmaxReduceSumUb);
    LoadAlign(target, srcUb + regCnt * floatRepSize);
    LoadAlign(prediction, reduceSumUb + regCnt * floatRepSize);
    if constexpr (!isAlign) {
        Select(target, target, zero, active);
        Select(prediction, prediction, zero, active);
    }
    RegTensor<float> probability, gradLow;
    Duplicate(gradLow, 0.0f);
    Reg::Move(probability, prediction, all);
    Mul(prediction, prediction, targetSum, all);
    Sub(keyGrad, prediction, target, all);
    RegTensor<float> massLow, prodError;
    LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(massLow, softmaxReduceSumUb + 1);
    Sub(prodError, zero, prediction, all);
    MulAddDst(prodError, probability, targetSum, all);
    MulAddDst(prodError, probability, massLow, all);
    Add(keyGrad, keyGrad, prodError, all);

    // Every head uses the same key gradient. Keep it in a register throughout the head loop.
    __ubuf__ INPUT_T* lowDst = dstUb + nIndexSize * gradPlaneKeys;
    UnalignRegForStore dwStore, lowStore;
    __ubuf__ float* dwLow = dwLowIn;
    for (uint16_t i = 0; i < nIndexSize; ++i) {
        RegTensor<float> relu, weight, weightedGrad, reluGrad, dw;
        LoadAlign(relu, reluUb + i * nBaseSize + regCnt * floatRepSize);
        if constexpr (!isAlign) {
            Select(relu, relu, zero, active);
        }
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(weight, weightUb + i);
        Mul(weightedGrad, keyGrad, relu, all);
        Add(weightedGrad, weightedGrad, zero, all);
        Mul(reluGrad, keyGrad, weight, all);
        MaskReg positive;
        Compare<T, AscendC::CMPMODE::GT>(positive, relu, zero, active);
        Select(reluGrad, reluGrad, zero, positive);
        RegTensor<INPUT_T> packed, even, odd;
        Cast<INPUT_T, float, castTraitZero>(packed, reluGrad, castMask);
        DeInterleave(even, odd, packed, packed);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            dstUb, even, blockStride, 1, storeMask);

        RegTensor<float> rounded, error, magnitude;
        Cast<float, INPUT_T, castTraitZero>(rounded, packed, all);
        Sub(error, reluGrad, rounded, all);
        Abs(magnitude, error, all);
        MaskReg finite;
        CompareScalar<float, CMPMODE::LE>(finite, magnitude, __FLT_MAX__, all);
        Select(error, error, zero, finite);
        Cast<INPUT_T, float, castTraitZero>(packed, error, castMask);
        DeInterleave(even, odd, packed, packed);
        StoreAlign<INPUT_T, Reg::DataCopyMode::DATA_BLOCK_COPY, Reg::PostLiteral::POST_MODE_UPDATE>(
            lowDst, even, blockStride, 1, storeMask);
        RegTensor<float> dwError;
        Reg::Move(dw, weightedGrad, all);
        Sub(dwError, zero, dw, all);
        MulAddDst(dwError, keyGrad, relu, all);
        MulAddDst(dwError, gradLow, relu, all);
        GradReduce(dw, dwError, all);

        RegTensor<float> accumulated;
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(accumulated, dwUb);
        RegTensor<float> carry, priorLow;
        LoadAlign<T, Reg::LoadDist::DIST_BRC_B32>(priorLow, dwLow);
        GradTwoSum(accumulated, carry, accumulated, dw, all);
        Add(priorLow, priorLow, carry, all);
        Add(priorLow, priorLow, dwError, all);
        GradTwoSum(accumulated, carry, accumulated, priorLow, all);
        StoreUnAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwLow, carry, lowStore, 1);
        StoreUnAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwUb, accumulated, dwStore, 1);
    }
    StoreUnAlignPost<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwUb, dwStore, 0);
    StoreUnAlignPost<T, Reg::PostLiteral::POST_MODE_UPDATE>(dwLow, lowStore, 0);
}

template <typename T, typename INPUT_T, bool isAlign, bool CorrectPeak = false, bool SplitGrad = false,
          bool CompactTailStore = false>
__aicore__ inline void ProcessVec6Vf(const LocalTensor<INPUT_T>& dstTensor, const LocalTensor<T>& dwTensor,
                                     const LocalTensor<T>& srcTensor, const LocalTensor<T>& softmaxReduceTensor,
                                     const LocalTensor<T>& weightTensor, const LocalTensor<T>& reduceSumTensor,
                                     const LocalTensor<T>& reluTensor, const uint32_t m, const uint32_t nIndexSize,
                                     const uint32_t nBaseSize, __ubuf__ int32_t* pairTags = nullptr,
                                     const int32_t peakLane = -1, __ubuf__ float* dwLowOverride = nullptr,
                                     const uint32_t gradPlaneKeys = 128)
{
    if (nIndexSize == 0) {
        return;
    }
    uint32_t alignCnt = m >> 6;
    uint32_t tailSize = m - (m >> 6 << 6);
    constexpr uint32_t nzRegisterElements = 64;
    uint32_t repeatSize = 64;
    uint32_t blockStride = nIndexSize;
    __ubuf__ T* srcUb = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ T* reluUb = (__ubuf__ T*)reluTensor.GetPhyAddr();
    __ubuf__ T* softmaxReduceSumUb = (__ubuf__ T*)softmaxReduceTensor.GetPhyAddr();
    __ubuf__ T* reduceSumUb = (__ubuf__ T*)reduceSumTensor.GetPhyAddr();
    __ubuf__ T* weightUb = (__ubuf__ T*)weightTensor.GetPhyAddr();
    __ubuf__ T* dwUb = (__ubuf__ T*)dwTensor.GetPhyAddr();
    __ubuf__ float* dwLowUb = dwLowOverride != nullptr ? dwLowOverride : reinterpret_cast<__ubuf__ float*>(dwUb) + 64;

    for (uint32_t regCnt = 0; regCnt < alignCnt; ++regCnt) {
        __ubuf__ INPUT_T* dstUb =
            (__ubuf__ INPUT_T*)dstTensor.GetPhyAddr() + (regCnt * nIndexSize) * nzRegisterElements;
        if constexpr (CorrectPeak) {
            if (peakLane >= 0 && static_cast<uint32_t>(peakLane) / floatRepSize == regCnt) {
                ProcessVec6BasicVF<T, INPUT_T, true, true>(dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb,
                                                           reduceSumUb, reluUb, regCnt, tailSize, nIndexSize, nBaseSize,
                                                           repeatSize, blockStride, pairTags, peakLane % floatRepSize);
                continue;
            }
        }
        if constexpr (SplitGrad) {
            ProcessVec6CompensatedVF<T, INPUT_T, true>(dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb, reduceSumUb,
                                                       reluUb, regCnt, tailSize, nIndexSize, nBaseSize, repeatSize,
                                                       blockStride, dwLowUb, gradPlaneKeys);
        } else {
            ProcessVec6BasicVF<T, INPUT_T, true>(dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb, reduceSumUb, reluUb,
                                                 regCnt, tailSize, nIndexSize, nBaseSize, repeatSize, blockStride,
                                                 pairTags);
        }
    }
    if constexpr (!isAlign) {
        __ubuf__ INPUT_T* dstUb =
            (__ubuf__ INPUT_T*)dstTensor.GetPhyAddr() + (alignCnt * nIndexSize) * nzRegisterElements;
        if constexpr (CorrectPeak) {
            if (peakLane >= 0 && static_cast<uint32_t>(peakLane) / floatRepSize == alignCnt) {
                ProcessVec6BasicVF<T, INPUT_T, false, true>(
                    dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb, reduceSumUb, reluUb, alignCnt, tailSize,
                    nIndexSize, nBaseSize, repeatSize, blockStride, nullptr, peakLane % floatRepSize);
                return;
            }
        }
        if constexpr (SplitGrad) {
            ProcessVec6CompensatedVF<T, INPUT_T, false>(dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb, reduceSumUb,
                                                        reluUb, alignCnt, tailSize, nIndexSize, nBaseSize, repeatSize,
                                                        blockStride, dwLowUb, gradPlaneKeys);
        } else {
            const uint32_t tailRepeatSize = (CompactTailStore && tailSize > 0) ? ((tailSize + 15U) & ~15U) : repeatSize;
            ProcessVec6BasicVF<T, INPUT_T, false>(dstUb, dwUb, srcUb, softmaxReduceSumUb, weightUb, reduceSumUb, reluUb,
                                                  alignCnt, tailSize, nIndexSize, nBaseSize, tailRepeatSize,
                                                  blockStride, nullptr);
        }
    }
}

// Find a dominant positive prediction gradient in the original index order. Prefer the first slot on ties.
__simd_vf__ inline void FindPeakGradient(__ubuf__ int32_t* result, __ubuf__ float* prediction, __ubuf__ float* target,
                                         __ubuf__ float* sum, uint32_t count)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> total, threshold, p, t, score;
    RegTensor<int32_t> slots, next;
    Duplicate(slots, INT32_MAX);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(total, sum);
    MaskReg positiveTotal;
    CompareScalar<float, CMPMODE::GT>(positiveTotal, total, 0.0f, all);
    Muls(threshold, total, 0.5f, all);
    uint32_t remaining = count;
    for (uint16_t chunk = 0; chunk < (count + 63) / 64; ++chunk) {
        MaskReg active = UpdateMask<float>(remaining);
        uint32_t start = chunk * 64;
        LoadAlign(p, prediction + start);
        LoadAlign(t, target + start);
        Mul(score, p, total, all);
        Sub(score, score, t, all);
        MaskReg dominant;
        Compare<float, CMPMODE::GT>(dominant, score, threshold, active);
        And(dominant, dominant, positiveTotal, all);
        Arange<int32_t>(next, static_cast<int32_t>(start));
        Select(next, next, slots, dominant);
        Min(slots, slots, next, all);
    }
    Reduce<ReduceType::MIN>(slots, slots, all);
    StoreAlign<int32_t, StoreDist::DIST_FIRST_ELEMENT_B32>(result, slots, all);
}

// The high part already feeds both cube gradients. Save its discarded fraction for the padded tail lane.
__simd_vf__ inline void SavePeakGradient(__ubuf__ float* residual, __ubuf__ float* weight, __ubuf__ float* relu,
                                         __ubuf__ float* prediction, __ubuf__ float* target, __ubuf__ float* sum,
                                         uint32_t heads)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> grad, p, t, total, zero;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(p, prediction);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(t, target);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(total, sum);
    Mul(grad, p, total, all);
    Sub(grad, grad, t, all);
    Duplicate(zero, 0.0f);
    RegTensor<int32_t> offsets;
    Arange<int32_t>(offsets, 0);
    Muls(offsets, offsets, 128, all);
    uint32_t remaining = heads;
    for (uint16_t chunk = 0; chunk < (heads + 63) / 64; ++chunk) {
        MaskReg active = UpdateMask<float>(remaining);
        uint32_t head = chunk * 64;
        RegTensor<float> r, w, product, rounded;
        Gather(r, relu + head * 128, reinterpret_cast<RegTensor<uint32_t>&>(offsets), active);
        LoadAlign(w, weight + head);
        Mul(product, grad, w, all);
        MaskReg positive;
        Compare<float, CMPMODE::GT>(positive, r, zero, active);
        Select(product, product, zero, positive);
        RegTensor<bfloat16_t> packed;
        Cast<bfloat16_t, float, castTraitZero>(packed, product, all);
        Cast<float, bfloat16_t, castTraitZero>(rounded, packed, all);
        Sub(product, product, rounded, all);
        Abs(rounded, product, all);
        MaskReg finite;
        CompareScalar<float, CMPMODE::LE>(finite, rounded, __FLT_MAX__, all);
        Select(product, product, zero, finite);
        StoreAlign(residual + head, product, active);
    }
}

__simd_vf__ inline void WritePeakGradient(__ubuf__ bfloat16_t* lane, __ubuf__ float* residual, uint32_t heads)
{
    MaskReg all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> offsets;
    Arange<int16_t>(offsets, int16_t(0));
    Muls(offsets, offsets, int16_t(16), all);
    for (uint16_t chunk = 0; chunk < (heads + 63) / 64; ++chunk) {
        uint32_t head = chunk * 64;
        uint32_t count = heads - head < 64 ? heads - head : 64;
        MaskReg active = UpdateMask<uint16_t>(count);
        RegTensor<float> value;
        RegTensor<bfloat16_t> packed, even, odd;
        LoadAlign(value, residual + head);
        Cast<bfloat16_t, float, castTraitZero>(packed, value, all);
        DeInterleave(even, odd, packed, packed);
        Scatter(lane + head * 16, even, reinterpret_cast<RegTensor<uint16_t>&>(offsets), active);
    }
}

__simd_vf__ inline void BuildSingleHeadRowGradient(__ubuf__ half* dest, __ubuf__ float* scores, __ubuf__ float* delta,
                                                   __ubuf__ float* product, __ubuf__ float* weight, uint16_t keyCount)
{
    auto all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w, zero;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(w, weight);
    Duplicate(zero, 0.f);
    for (uint16_t x = 0; x < keyCount; x += 64) {
        uint32_t left = keyCount - x;
        auto valid = UpdateMask<float>(left);
        RegTensor<float> a, g, y;
        RegTensor<half> p;
        LoadAlign(a, scores + x);
        LoadAlign(g, delta + x);
        Mul(y, a, g, all);
        StoreAlign(product + x, y, valid);
        MaskReg positive;
        Compare<float, CMPMODE::GT>(positive, a, zero, valid);
        Mul(y, g, w, all);
        Select(y, y, zero, positive);
        Cast<half, float, castTraitZero>(p, y, all);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(dest + x, p, all);
    }
}
} // namespace AscendC

#endif // VF_PROCESS_VEC6_KL_LOSS_GRAD_ARCH92_H
