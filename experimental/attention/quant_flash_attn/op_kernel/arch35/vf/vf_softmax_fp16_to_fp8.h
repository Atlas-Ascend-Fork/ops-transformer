/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef VF_SOFTMAX_FP16_TO_FP8_H_
#define VF_SOFTMAX_FP16_TO_FP8_H_

#include "kernel_tensor.h"

namespace QFA_KERNEL {
namespace QfaVectorApi {

using namespace AscendC;
using namespace AscendC::Reg;

template <bool kTail, bool kPScale>
__simd_vf__ inline void VfSoftmaxFp16ToFp8(__ubuf__ half* sData, __ubuf__ half* scratchBuf, __ubuf__ half* kOutBuf,
                                           __ubuf__ half* accMaxBuf, __ubuf__ float* rescaleBuf,
                                           __ubuf__ float* scratchF, __ubuf__ uint8_t* pnzIdxBuf,
                                           __ubuf__ float* rowSumBuf, __ubuf__ float* taskFactorBuf, bool isFirstTask,
                                           float pScale)
{
    constexpr uint16_t kRowGroupNum = 4U;
    constexpr uint16_t kColGroupNum = 16U;
    constexpr uint16_t kRowNum = 64U;
    constexpr uint32_t kRowGroupElem = 256U;
    constexpr uint32_t kColGroupElem = 1024U;
    constexpr uint32_t kUpperHalfElem = 128U;
    // 一个半区的 S 占 16,384 half（64 行 x 256 列）；整个 task 的两半在 UB 里连续
    constexpr uint32_t kHalfColSpan = 16384U;
    constexpr half kFp16Min = static_cast<half>(-65504.0f);
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr half kInvLn2Half = static_cast<half>(1.4426950408889634f);
    // S/P8 的字节偏移（P8 在 S 段内原地压缩，块尺寸与 S 相同）
    constexpr uint32_t kSColChunkElem = 2048U;     // S/P8 一个 32 列块（64 行 x 32 列）
    constexpr uint32_t kSColChunkHalfElem = 1024U; // 该块的上/下半各 32 行 x 32 列
    constexpr uint32_t kPHalfSpanBytes = 32768U;   // P 半区字节跨度（S 一个 16KB 半区的 2 倍）
    constexpr uint32_t kPRowGroupBytes = 512U;     // P 一个行组 16 行 x 32 列 fp8
    constexpr uint32_t kPColChunkBytes = 2048U;    // P 一个 32 列块 64 行 x 32 列 fp8
    constexpr uint32_t kPRowGroupHalfBytes = kPRowGroupBytes / 2U; // 行组上/下半各 8 行 x 32 列
    constexpr int32_t kExpClampMin = -126; // 2^d 的最负规格化指数（避免非规格化）
    constexpr int32_t kE8M0Bias = 127;
    constexpr int32_t kFloatExpShift = 23;

    RegTensor<half> vregInUp;
    RegTensor<half> vregInLow;
    RegTensor<half> vregMaxUp;
    RegTensor<half> vregMaxLow;
    UnalignReg uregMax;
    MaskReg pregAllH = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregRow64 = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregAllF = CreateMask<float, MaskPattern::ALL>();

    // 跨 task 可见性：上一 task 的 rowSum store → 本 task 的 rowSum load
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    for (uint16_t i = 0U; i < kRowGroupNum; ++i) {
        const uint32_t rowBase = i * kRowGroupElem;
        Duplicate(vregMaxUp, kFp16Min, pregAllH);
        Duplicate(vregMaxLow, kFp16Min, pregAllH);
        // 两半各 16,384 half 一起扫描，行 max 覆盖全 512 列，故整个 task 采用单一 k
        for (uint16_t h = 0U; h < 2U; ++h) {
            const uint32_t halfBase = h * kHalfColSpan;
            for (uint16_t j = 0U; j < kColGroupNum; ++j) {
                const uint32_t colBase = halfBase + j * kColGroupElem;
                LoadAlign(vregInUp, sData + rowBase + colBase);
                LoadAlign(vregInLow, sData + rowBase + colBase + kUpperHalfElem);
                Max(vregMaxUp, vregMaxUp, vregInUp, pregAllH);
                Max(vregMaxLow, vregMaxLow, vregInLow, pregAllH);
            }
        }
        ReduceDataBlock<ReduceType::MAX>(vregMaxUp, vregMaxUp, pregAllH);
        ReduceDataBlock<ReduceType::MAX>(vregMaxLow, vregMaxLow, pregAllH);
        __ubuf__ half* pDst = scratchBuf + i * 16U;
        StoreUnAlign<half, PostLiteral::POST_MODE_UPDATE>(pDst, vregMaxUp, uregMax, 8U);
        StoreUnAlign<half, PostLiteral::POST_MODE_UPDATE>(pDst, vregMaxLow, uregMax, 8U);
        StoreUnAlignPost<half, PostLiteral::POST_MODE_UPDATE>(pDst, uregMax, 0);
    }
    (void)kInvLn2;

    // 行 max 经 StoreUnAlign/Post 写入 UB，整数 k 段要读同一块 => 必须插 VEC_STORE -> VEC_LOAD 同步
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ===== 整数 k：k = ceil(max x 1/ln2)，再与 accMax 取大（half 域，64 行一次） =====
    RegTensor<half> vregRowMax;
    RegTensor<half> vregK;
    RegTensor<half> vregAcc;
    RegTensor<half> vregKUsed;
    LoadAlign(vregRowMax, scratchBuf);
    Muls(vregRowMax, vregRowMax, kInvLn2Half, pregRow64);
    Truncate<half, RoundMode::CAST_CEIL>(vregK, vregRowMax, pregRow64);

    // 行块首个 task：accMax = -65504（fp16 最小有限数），保证取 max 后等于本块自己的 k
    if (isFirstTask) {
        Duplicate(vregAcc, kFp16Min, pregRow64);
    } else {
        LoadAlign(vregAcc, accMaxBuf);
    }
    Max(vregKUsed, vregK, vregAcc, pregRow64);

    StoreAlign(accMaxBuf, vregKUsed, pregRow64);
    StoreAlign(kOutBuf, vregKUsed, pregRow64);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // ===== d = K_old - k_used（≤0）：bits(2^d) = ((d+127) << 23)，d ∈ [-126,0]（可表示为规格化指数） =====
    RegTensor<half> vregD;
    RegTensor<half> vregSpread;
    RegTensor<half> vregZero;
    RegTensor<int32_t> vregDInt;
    RegTensor<int32_t> vregShift;
    RegTensor<float> vregFactor;
    // [RegBase-native] 引用型非类型模板参数要求 static 存储期
    static constexpr CastTrait kTraitIntFloor = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                 RoundMode::CAST_FLOOR};
    MaskReg pregAllI32 = CreateMask<int32_t, MaskPattern::ALL>();
    if (isFirstTask) {
        Duplicate(vregFactor, 1.0f, pregAllF);
    } else {
        Sub(vregD, vregAcc, vregKUsed, pregRow64);
        Duplicate(vregZero, static_cast<half>(0.0f), pregRow64);
        Interleave<half>(vregSpread, vregZero, vregD, vregZero);
        Cast<int32_t, half, kTraitIntFloor>(vregDInt, vregSpread, pregAllI32);
        Maxs(vregDInt, vregDInt, kExpClampMin, pregAllI32);
        Adds(vregDInt, vregDInt, kE8M0Bias, pregAllI32);
        Duplicate(vregShift, kFloatExpShift, pregAllI32);
        ShiftLeft(vregDInt, vregDInt, vregShift, pregAllI32);
        vregFactor = reinterpret_cast<RegTensor<float>&>(vregDInt);
    }
    StoreAlign(rescaleBuf, vregFactor, pregAllF);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    // 跨 S2 块因子（给 V2）：本 task 的 2^(K_prev_task − K_cur_task)，一次写入
    StoreAlign(taskFactorBuf, vregFactor, pregAllF);

    constexpr half kLn2H = static_cast<half>(0.6931471805599453f);

    // ===== exp + 量化 + 行和：4 个行组 ×（32 列块、up/low 两半）→ 2048 B row-major =====
    static constexpr CastTrait kT0 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT1 = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT2 = {RegLayout::TWO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT3 = {RegLayout::THREE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    // p_scale 分支：P' 可超 e4m3 上界 448，量化需显式 SAT 饱和到 ±448；基线 p==1 路径保持 NO_SAT
    static constexpr CastTrait kT0Sat = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT1Sat = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT2Sat = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr CastTrait kT3Sat = {RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    RegTensor<half> vregRefUp;
    RegTensor<half> vregRefLow;
    RegTensor<half> vregSUp0;
    RegTensor<half> vregSUp1;
    RegTensor<half> vregSLow0;
    RegTensor<half> vregSLow1;
    RegTensor<float> vregExpUp0;
    RegTensor<float> vregExpUp1;
    RegTensor<float> vregExpUp2;
    RegTensor<float> vregExpUp3;
    RegTensor<float> vregExpLow0;
    RegTensor<float> vregExpLow1;
    RegTensor<float> vregExpLow2;
    RegTensor<float> vregExpLow3;
    RegTensor<float> vregRowSumUp;
    RegTensor<float> vregRowSumLow;
    RegTensor<float> vregRowSumPrev;
    RegTensor<float> vregFactorSlice;
    RegTensor<float> vregLo;
    RegTensor<float> vregHi;
    RegTensor<fp8_e4m3fn_t> vregQ0;
    RegTensor<fp8_e4m3fn_t> vregQ1;
    RegTensor<fp8_e4m3fn_t> vregQ2;
    RegTensor<fp8_e4m3fn_t> vregQ3;
    RegTensor<uint8_t> vregPA;
    RegTensor<uint8_t> vregPB;
    RegTensor<uint8_t> vregPU;
    RegTensor<uint8_t> vregIdx;
    UnalignReg uregRowSum;
    MaskReg pregAllU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg pregB8x128 = CreateMask<uint8_t, MaskPattern::VL128>();
    // P 原地压缩：本半区的 P 就写在 sData 段首（16 KB）
    __ubuf__ uint8_t* pPOut = reinterpret_cast<__ubuf__ uint8_t*>(sData);
    LoadAlign(vregIdx, pnzIdxBuf);

    // 行块首个 task 清零行和（唯一的运行期分支）；其余恒乘 2^d 再加
    if (isFirstTask) {
        Duplicate(vregRowSumUp, 0.0f, pregAllF);
        StoreAlign(rowSumBuf, vregRowSumUp, pregAllF);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    for (uint16_t i = 0U; i < kRowGroupNum; ++i) {
        // 本行组 16 行的 k*ln2（DIST_E2B_B16：每 16 lane 共享一份）
        LoadAlign<half, LoadDist::DIST_E2B_B16>(vregRefUp, kOutBuf + i * 16U);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(vregRefLow, kOutBuf + i * 16U + 8U);
        Muls(vregRefUp, vregRefUp, kLn2H, pregRow64);
        Muls(vregRefLow, vregRefLow, kLn2H, pregRow64);
        Duplicate(vregRowSumUp, 0.0f, pregAllF);
        Duplicate(vregRowSumLow, 0.0f, pregAllF);

        // 每个 j：4 条 Load 取 +0/+1024/+128/+1024+128 各 128 half；打包回 Up 组(+0)、Low 组(+256)
        for (uint16_t h = 0U; h < 2U; ++h) {
            __ubuf__ half* sHalf = sData + h * kHalfColSpan + i * kRowGroupElem;
            const uint32_t pBase = h * kPHalfSpanBytes + i * kPRowGroupBytes;
            for (uint16_t j = 0U; j < 8U; ++j) {
                LoadAlign(vregSUp0, sHalf + j * kSColChunkElem + 0U);
                LoadAlign(vregSUp1, sHalf + j * kSColChunkElem + kSColChunkHalfElem);
                LoadAlign(vregSLow0, sHalf + j * kSColChunkElem + kUpperHalfElem);
                LoadAlign(vregSLow1, sHalf + j * kSColChunkElem + kUpperHalfElem + kSColChunkHalfElem);
                ExpSub<float, half, RegLayout::ZERO>(vregExpUp0, vregSUp0, vregRefUp, pregRow64);
                ExpSub<float, half, RegLayout::ONE>(vregExpUp2, vregSUp0, vregRefUp, pregRow64);
                ExpSub<float, half, RegLayout::ZERO>(vregExpUp1, vregSUp1, vregRefUp, pregRow64);
                ExpSub<float, half, RegLayout::ONE>(vregExpUp3, vregSUp1, vregRefUp, pregRow64);
                ExpSub<float, half, RegLayout::ZERO>(vregExpLow0, vregSLow0, vregRefLow, pregRow64);
                ExpSub<float, half, RegLayout::ONE>(vregExpLow2, vregSLow0, vregRefLow, pregRow64);
                ExpSub<float, half, RegLayout::ZERO>(vregExpLow1, vregSLow1, vregRefLow, pregRow64);
                ExpSub<float, half, RegLayout::ONE>(vregExpLow3, vregSLow1, vregRefLow, pregRow64);
                if constexpr (kPScale) {
                    // [p_scale] exp 后、行和与 fp8 Cast 前乘 p；P 与和同时缩放，softmax 不变，LSE 多 ln(p)
                    Muls(vregExpUp0, vregExpUp0, pScale, pregAllF);
                    Muls(vregExpUp1, vregExpUp1, pScale, pregAllF);
                    Muls(vregExpUp2, vregExpUp2, pScale, pregAllF);
                    Muls(vregExpUp3, vregExpUp3, pScale, pregAllF);
                    Muls(vregExpLow0, vregExpLow0, pScale, pregAllF);
                    Muls(vregExpLow1, vregExpLow1, pScale, pregAllF);
                    Muls(vregExpLow2, vregExpLow2, pScale, pregAllF);
                    Muls(vregExpLow3, vregExpLow3, pScale, pregAllF);
                    // p<=65504 时只在 fp8 Cast 处可能超 e4m3 上界 448，故用 SAT 版 Cast
                } else {
                    (void)pScale; // p==1：基线实例，无任何额外指令
                }
                // 行和累加量化前的 fp32 exp（尾块无效列已由掩码置 0）
                Add(vregRowSumUp, vregRowSumUp, vregExpUp0, pregAllF);
                Add(vregRowSumLow, vregRowSumLow, vregExpLow0, pregAllF);
                Add(vregRowSumUp, vregRowSumUp, vregExpUp2, pregAllF);
                Add(vregRowSumLow, vregRowSumLow, vregExpLow2, pregAllF);
                Add(vregRowSumUp, vregRowSumUp, vregExpUp1, pregAllF);
                Add(vregRowSumUp, vregRowSumUp, vregExpUp3, pregAllF);
                Add(vregRowSumLow, vregRowSumLow, vregExpLow1, pregAllF);
                Add(vregRowSumLow, vregRowSumLow, vregExpLow3, pregAllF);
                if constexpr (kPScale) {
                    Cast<fp8_e4m3fn_t, float, kT0Sat>(vregQ0, vregExpUp0, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT1Sat>(vregQ1, vregExpUp1, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT2Sat>(vregQ2, vregExpUp2, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT3Sat>(vregQ3, vregExpUp3, pregAllF);
                } else {
                    Cast<fp8_e4m3fn_t, float, kT0>(vregQ0, vregExpUp0, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT1>(vregQ1, vregExpUp1, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT2>(vregQ2, vregExpUp2, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT3>(vregQ3, vregExpUp3, pregAllF);
                }
                Or(vregPA, reinterpret_cast<RegTensor<uint8_t>&>(vregQ0), reinterpret_cast<RegTensor<uint8_t>&>(vregQ2),
                   pregAllU8);
                Or(vregPB, reinterpret_cast<RegTensor<uint8_t>&>(vregQ1), reinterpret_cast<RegTensor<uint8_t>&>(vregQ3),
                   pregAllU8);
                Or(vregPU, vregPA, vregPB, pregAllU8);
                Gather(vregPU, vregPU, vregIdx);
                StoreAlign(pPOut + pBase + j * kPColChunkBytes + 0U, vregPU, pregAllU8);
                if constexpr (kPScale) {
                    Cast<fp8_e4m3fn_t, float, kT0Sat>(vregQ0, vregExpLow0, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT1Sat>(vregQ1, vregExpLow1, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT2Sat>(vregQ2, vregExpLow2, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT3Sat>(vregQ3, vregExpLow3, pregAllF);
                } else {
                    Cast<fp8_e4m3fn_t, float, kT0>(vregQ0, vregExpLow0, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT1>(vregQ1, vregExpLow1, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT2>(vregQ2, vregExpLow2, pregAllF);
                    Cast<fp8_e4m3fn_t, float, kT3>(vregQ3, vregExpLow3, pregAllF);
                }
                Or(vregPA, reinterpret_cast<RegTensor<uint8_t>&>(vregQ0), reinterpret_cast<RegTensor<uint8_t>&>(vregQ2),
                   pregAllU8);
                Or(vregPB, reinterpret_cast<RegTensor<uint8_t>&>(vregQ1), reinterpret_cast<RegTensor<uint8_t>&>(vregQ3),
                   pregAllU8);
                Or(vregPU, vregPA, vregPB, pregAllU8);
                Gather(vregPU, vregPU, vregIdx);
                StoreAlign(pPOut + pBase + j * kPColChunkBytes + kPRowGroupHalfBytes, vregPU, pregAllU8);
            }
        }
        // [RegBase-native] ReduceDataBlock：32B lane 组内按列归约（SUM），arch35 RegBase 原生指令
        ReduceDataBlock<ReduceType::SUM>(vregRowSumUp, vregRowSumUp, pregAllF);
        ReduceDataBlock<ReduceType::SUM>(vregRowSumLow, vregRowSumLow, pregAllF);
        // 行和 = 旧行和 x 2^d + 本半区 exp 之和（只用到前 8 个 lane = 本行组上下各 8 行）
        if (!isFirstTask) {
            LoadAlign(vregRowSumPrev, rowSumBuf + i * 16U);
            LoadAlign(vregFactorSlice, rescaleBuf + i * 16U);
            Mul(vregRowSumPrev, vregRowSumPrev, vregFactorSlice, pregAllF);
            Add(vregRowSumUp, vregRowSumUp, vregRowSumPrev, pregAllF);
            LoadAlign(vregRowSumPrev, rowSumBuf + i * 16U + 8U);
            LoadAlign(vregFactorSlice, rescaleBuf + i * 16U + 8U);
            Mul(vregRowSumPrev, vregRowSumPrev, vregFactorSlice, pregAllF);
            Add(vregRowSumLow, vregRowSumLow, vregRowSumPrev, pregAllF);
        }
        __ubuf__ float* pSum = rowSumBuf + i * 16U;
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(pSum, vregRowSumUp, uregRowSum, 8U);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(pSum, vregRowSumLow, uregRowSum, 8U);
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(pSum, uregRowSum, 0);
    }
}

__aicore__ inline void SoftmaxFp16ToFp8(const LocalTensor<half>& mm1ResUB, uint32_t segBase,
                                        const LocalTensor<half>& scratchUB, const LocalTensor<half>& kOutUB,
                                        const LocalTensor<half>& accMaxUB, const LocalTensor<float>& rescaleUB,
                                        const LocalTensor<float>& scratchFUB, const LocalTensor<uint8_t>& pnzIdxUB,
                                        const LocalTensor<float>& rowSumUB, const LocalTensor<float>& taskFactorUB,
                                        bool isFirstTask, bool isTail, float pScale)
{
    __ubuf__ half* sData = reinterpret_cast<__ubuf__ half*>(mm1ResUB.GetPhyAddr()) + segBase;
    __ubuf__ half* scratch = reinterpret_cast<__ubuf__ half*>(scratchUB.GetPhyAddr());
    __ubuf__ half* kOut = reinterpret_cast<__ubuf__ half*>(kOutUB.GetPhyAddr());
    __ubuf__ half* accMax = reinterpret_cast<__ubuf__ half*>(accMaxUB.GetPhyAddr());
    __ubuf__ float* rescale = reinterpret_cast<__ubuf__ float*>(rescaleUB.GetPhyAddr());
    __ubuf__ float* scratchF = reinterpret_cast<__ubuf__ float*>(scratchFUB.GetPhyAddr());
    __ubuf__ uint8_t* pnzIdx = reinterpret_cast<__ubuf__ uint8_t*>(pnzIdxUB.GetPhyAddr());
    __ubuf__ float* rowSum = reinterpret_cast<__ubuf__ float*>(rowSumUB.GetPhyAddr());
    __ubuf__ float* taskFactor = reinterpret_cast<__ubuf__ float*>(taskFactorUB.GetPhyAddr());
    if (isTail) {
        if (pScale == 1.0f) {
            VfSoftmaxFp16ToFp8<true, false>(sData, scratch, kOut, accMax, rescale, scratchF, pnzIdx, rowSum, taskFactor,
                                            isFirstTask, pScale);
        } else {
            VfSoftmaxFp16ToFp8<true, true>(sData, scratch, kOut, accMax, rescale, scratchF, pnzIdx, rowSum, taskFactor,
                                           isFirstTask, pScale);
        }
    } else {
        if (pScale == 1.0f) {
            VfSoftmaxFp16ToFp8<false, false>(sData, scratch, kOut, accMax, rescale, scratchF, pnzIdx, rowSum,
                                             taskFactor, isFirstTask, pScale);
        } else {
            VfSoftmaxFp16ToFp8<false, true>(sData, scratch, kOut, accMax, rescale, scratchF, pnzIdx, rowSum, taskFactor,
                                            isFirstTask, pScale);
        }
    }
}
} // namespace QfaVectorApi
} // namespace QFA_KERNEL

#endif
