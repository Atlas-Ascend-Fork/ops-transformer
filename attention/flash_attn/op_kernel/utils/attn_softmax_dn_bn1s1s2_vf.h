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
 * \file attn_softmax_dn_bn1s1s2_vf.h
 * \brief 不合轴 DN(template 2, BN1_S1 分核) 的 softmax 向量化计算, 只给 mask_mode=3 用。
 *
 * 和 common 目录里那份非量化 DN softmax 实现(ProcessVec1DnUpdateVF)的关系:
 *   - 输出的 P(softmax 的分子)在 UB 里按"两个 32 行半区、中间隔 64 个元素"摆放
 *     (详见下面 ProcessVec1DnLineVF 的注释), 随后搬去 L1 的地址也按这个布局取,
 *     这样外面 vec block 的搬运代码一行都不用改;
 *   - 遮挡关系不再从 GM 读 bool 表, 而是按"第几行、第几列"现算(见下面 maskLine 的说明);
 *   - 只做"已经有 sum/max, 接着往后累加"这一种情况(FA 每次都会先 ResetSoftmaxBuffer),
 *     不做 sink, 也不做量化;
 * 以后改 common 那份实现时, 要回头确认这里是否也要跟着改。
 */

#ifndef FLASH_ATTN_ATTN_SOFTMAX_DN_BN1S1S2_VF_H_
#define FLASH_ATTN_ATTN_SOFTMAX_DN_BN1S1S2_VF_H_

#include "kernel_tensor.h"
#include "../../../common/op_kernel/arch35/vf/vf_basic_block_utils.h"

namespace FlashAttnKernel {
using namespace AscendC;
using namespace Reg;
using namespace FaVectorApi;

template <typename T>
__simd_callee__ inline void DeInterleaveLow(RegTensor<T>& dst, RegTensor<T>& src0, RegTensor<T>& src1)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    Reg::DeInterleave<T, Reg::HighLowPart::LOWEST>(dst, src0, src1);
#else
    RegTensor<T> unusedHigh;
    Reg::DeInterleave(dst, unusedHigh, src0, src1);
#endif
}

/*!
 * \brief 不合轴 DN 的 softmax 向量化计算(接着已有 sum/max 继续累加), 可选 causal 遮挡。
 *
 * 遮挡规则: 第 row 行能看到第 col 列, 当且仅当 maskLine + row >= col。
 *           maskLine 是"本块第 0 行能看到的最后一个块内列号", 每往下一行多看一列;
 *           被挡住的格子写成一个极小值, 后面算 exp 时它自然变成 0。
 * 缩放系数: NEED_MASK=true 时先乘 scale 再做遮挡(被挡的格子就是极小值本身, 不会再乘 scale);
 *           NEED_MASK=false 时和原实现一样, 先拿原始分数求 max, 算 exp 前再乘 scale。
 *
 * P 在 UB 里的摆法(32 列一组, 组内 8 个 544B 槽, 列粒度因此降到 2 列):
 *   组基址 = 组号 g * 4352B; 槽序 = k0.m0 k0.m1 k0.m2 k0.m3 | k1.m0 k1.m1 k1.m2 k1.m3;
 *   每个槽 = 512B 的 16x16 fractal + 32B pad(= 17 个 DataBlock = 544B), 列主序:
 *   槽(k_sub, m) 里第 i 列占 [i*32, i*32+32), 即一个 32B 块 = 某列的 16 行。
 *   于是一列 64 行 = 4 个 32B 块, 落在 m0..m3 四个槽里; 一条 StoreAlign<DATA_BLOCK_COPY>
 *   写 8 个块、块距 17 个 DataBlock, 恰好是 (列 c 的 4 个行块 | 列 c+16 的 4 个行块)。
 *   地址: off(g, c', m) = g*4352 + ((c'/16)*4 + m)*544 + (c'%16)*32, 容量 ceil(s2/32)*4352B。
 *   每 fractal 一个 pad 是必须的: 纯 NZ(512B 步长)8 块同 bank 相位会撞 bank, 组内单个 pad
 *   又让 8 块步长不均匀, 只有 544B(17 个 DataBlock, 奇数)同时满足均匀步长与相位错开。
 *   vec block 搬去 L1 时按 fractal 取数(源 544B / 目的 512B 递增)。
 */
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
constexpr uint32_t UB_BANK_NUM = 2U;
#else
constexpr uint32_t UB_BANK_NUM = 4U;
#endif
constexpr uint32_t DN_SCORE_GAP_COLS = UB_BANK_NUM / 2U; // gap的列数(S2)为bank数的一半，每列256B

template <typename T, typename T2, bool NEED_MASK, uint16_t tileCols = 128>
__simd_vf__ inline void ProcessVec1DnLineVF(__ubuf__ T2* pOutBuf, __ubuf__ float* scoreBuf,
                                            __ubuf__ float* maxRescaleBuf, __ubuf__ float* runningSumBuf,
                                            __ubuf__ float* runningMaxBuf, const uint32_t rowStride,
                                            const uint32_t validColCount, const T scale, const T minValue,
                                            const int64_t maskLine, const uint16_t part0Len)
{
    (void)maskLine;
    const float inputScale = static_cast<float>(scale);
    // 半区配对布局：part0=S2[0,part0Len) 在区 0，part1=S2[part0Len,actS2) 在物理列 P1_OFF
    // （= tileCols/2+GAP，编译期常量）。满 tile 即 part0Len=half、无补列；循环上界统一 runtime。
    constexpr uint16_t HALF_COLS = static_cast<uint16_t>(tileCols / 2U);
    constexpr uint32_t SCORE_GAP_COLS = DN_SCORE_GAP_COLS;
    constexpr uint32_t P_STRIDE = static_cast<uint32_t>(HALF_COLS) + 1U;
    constexpr uint32_t P1_OFF = static_cast<uint32_t>(HALF_COLS) + static_cast<uint32_t>(SCORE_GAP_COLS);
    constexpr uint32_t P_COL_ELEMS = 32U / sizeof(T2);
    const uint16_t pairCount = static_cast<uint16_t>(part0Len >> 1U);
    static_assert((HALF_COLS % 2U) == 0U, "half columns must be even");

    RegTensor<float> score0, score1, score2, score3;
    RegTensor<float> tileMax0, tileMax1, tileMax2, tileMax3;
    RegTensor<float> maskedFillValue;
    RegTensor<float> runningMaxValue;
    RegTensor<float> expValue0, expValue1, expValue2, expValue3;
    RegTensor<float> expSum0, expSum1, expSum2, expSum3;
    RegTensor<float> sumTmp0, sumTmp1;
    RegTensor<float> rowLimitValue, colBaseValue, colValue1, colValue2, colValue3;
    RegTensor<T2> expEven, expOdd, packed;
    MaskReg allLanesF32, allLanesB16, packLanesB16, validRowMask;
    MaskReg visible0, visible1, visible2, visible3;

    allLanesF32 = CreateMask<T, MaskPattern::ALL>();
    allLanesB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    uint32_t packLaneCount = 128ULL;
    packLanesB16 = UpdateMask<uint16_t>(packLaneCount);
    uint32_t validRowCount = rowStride;
    validRowMask = UpdateMask<T>(validRowCount);

    Duplicate(tileMax0, minValue);
    Duplicate(tileMax1, minValue);
    Duplicate(tileMax2, minValue);
    Duplicate(tileMax3, minValue);
    Duplicate(maskedFillValue, minValue);

    // 补 minValue：part0 的 [actS2, part0Len)（仅单区回退 r0>actS2 时非空）与
    // part1 的 [actS2-part0Len, part0Len)；满 tile 两个循环都是 0 次。
    for (uint16_t col = static_cast<uint16_t>(validColCount); col < part0Len; ++col) {
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + static_cast<uint32_t>(col) * rowStride, maskedFillValue,
                                                     validRowMask);
    }
    const uint16_t secondLocalStart = (validColCount > part0Len) ? static_cast<uint16_t>(validColCount - part0Len) : 0U;
    for (uint16_t col = secondLocalStart; col < part0Len; ++col) {
        StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + (static_cast<uint32_t>(col) + P1_OFF) * rowStride,
                                                     maskedFillValue, validRowMask);
    }
    mem_bar(VST_VLD);

    if constexpr (NEED_MASK) {
        Arange(rowLimitValue, static_cast<float>(maskLine));
        Duplicate(colBaseValue, 0.0f);
    }

    for (uint16_t i = 0U; i < pairCount; ++i) {
        const uint32_t p0 = static_cast<uint32_t>(i) * 2U;
        const uint32_t p1 = p0 + 1U;
        const uint32_t p2 = p0 + P1_OFF;
        const uint32_t p3 = p2 + 1U;
        LoadAlign(score0, scoreBuf + p0 * rowStride);
        LoadAlign(score1, scoreBuf + p1 * rowStride);
        LoadAlign(score2, scoreBuf + p2 * rowStride);
        LoadAlign(score3, scoreBuf + p3 * rowStride);
        if constexpr (NEED_MASK) {
            Muls(score0, score0, inputScale, allLanesF32);
            Muls(score1, score1, inputScale, allLanesF32);
            Muls(score2, score2, inputScale, allLanesF32);
            Muls(score3, score3, inputScale, allLanesF32);
            Adds(colValue1, colBaseValue, 1.0f, allLanesF32);
            Adds(colValue2, colBaseValue, static_cast<float>(part0Len), allLanesF32);
            Adds(colValue3, colValue2, 1.0f, allLanesF32);
            Compare<T, CMPMODE::GE>(visible0, rowLimitValue, colBaseValue, allLanesF32);
            Compare<T, CMPMODE::GE>(visible1, rowLimitValue, colValue1, allLanesF32);
            Compare<T, CMPMODE::GE>(visible2, rowLimitValue, colValue2, allLanesF32);
            Compare<T, CMPMODE::GE>(visible3, rowLimitValue, colValue3, allLanesF32);
            Select(score0, score0, maskedFillValue, visible0);
            Select(score1, score1, maskedFillValue, visible1);
            Select(score2, score2, maskedFillValue, visible2);
            Select(score3, score3, maskedFillValue, visible3);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + p0 * rowStride, score0, validRowMask);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + p1 * rowStride, score1, validRowMask);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + p2 * rowStride, score2, validRowMask);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(scoreBuf + p3 * rowStride, score3, validRowMask);
            Adds(colBaseValue, colBaseValue, 2.0f, allLanesF32);
        }
        Max(tileMax0, tileMax0, score0, allLanesF32);
        Max(tileMax1, tileMax1, score1, allLanesF32);
        Max(tileMax2, tileMax2, score2, allLanesF32);
        Max(tileMax3, tileMax3, score3, allLanesF32);
    }

    LoadAlign(runningMaxValue, runningMaxBuf);
    Max(tileMax0, tileMax0, tileMax2, allLanesF32);
    Max(tileMax1, tileMax1, tileMax3, allLanesF32);
    Max(tileMax0, tileMax0, tileMax1, allLanesF32);
    if constexpr (!NEED_MASK) {
        Muls(tileMax0, tileMax0, inputScale, allLanesF32);
    }
    Max(tileMax0, tileMax0, runningMaxValue, allLanesF32);

    FusedExpSub(runningMaxValue, runningMaxValue, tileMax0, allLanesF32);
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)runningMaxBuf, tileMax0, allLanesB16);
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)maxRescaleBuf, runningMaxValue, allLanesB16);

    Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(expSum0, 0, allLanesF32);
    Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(expSum1, 0, allLanesF32);
    Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(expSum2, 0, allLanesF32);
    Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(expSum3, 0, allLanesF32);

    for (uint16_t i = 0U; i < pairCount; ++i) {
        const uint32_t p0 = static_cast<uint32_t>(i) * 2U;
        const uint32_t p1 = p0 + 1U;
        const uint32_t p2 = p0 + P1_OFF;
        const uint32_t p3 = p2 + 1U;
        LoadAlign(score0, scoreBuf + p0 * rowStride);
        LoadAlign(score1, scoreBuf + p1 * rowStride);
        LoadAlign(score2, scoreBuf + p2 * rowStride);
        LoadAlign(score3, scoreBuf + p3 * rowStride);
        if constexpr (!NEED_MASK) {
            Muls(score0, score0, inputScale, allLanesF32);
            Muls(score1, score1, inputScale, allLanesF32);
            Muls(score2, score2, inputScale, allLanesF32);
            Muls(score3, score3, inputScale, allLanesF32);
        }
        FusedExpSub(expValue0, score0, tileMax0, allLanesF32);
        FusedExpSub(expValue1, score1, tileMax0, allLanesF32);
        FusedExpSub(expValue2, score2, tileMax0, allLanesF32);
        FusedExpSub(expValue3, score3, tileMax0, allLanesF32);

        Cast<T2, T, castTraitZero>(expEven, expValue0, allLanesF32);
        Cast<T2, T, castTraitZero>(expOdd, expValue2, allLanesF32);
        DeInterleaveLow(packed, expEven, expOdd);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY>(pOutBuf + p0 * P_COL_ELEMS, packed, P_STRIDE, packLanesB16);
        Cast<T2, T, castTraitZero>(expEven, expValue1, allLanesF32);
        Cast<T2, T, castTraitZero>(expOdd, expValue3, allLanesF32);
        DeInterleaveLow(packed, expEven, expOdd);
        StoreAlign<T2, Reg::DataCopyMode::DATA_BLOCK_COPY>(pOutBuf + p1 * P_COL_ELEMS, packed, P_STRIDE, packLanesB16);

        Add(expSum0, expValue0, expSum0, allLanesF32);
        Add(expSum1, expValue1, expSum1, allLanesF32);
        Add(expSum2, expValue2, expSum2, allLanesF32);
        Add(expSum3, expValue3, expSum3, allLanesF32);
    }

    Add(sumTmp0, expSum2, expSum0, allLanesF32);
    Add(sumTmp1, expSum3, expSum1, allLanesF32);
    Add(sumTmp0, sumTmp0, sumTmp1, allLanesF32);
    RegTensor<float> prevSumValue;
    LoadAlign(prevSumValue, runningSumBuf);
    Mul(prevSumValue, runningMaxValue, prevSumValue, allLanesF32);
    Add(prevSumValue, prevSumValue, sumTmp0, allLanesF32);
    StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)runningSumBuf, prevSumValue, allLanesF32);
}

template <typename T, typename T2, bool NEED_MASK, uint16_t tileCols = 128>
__aicore__ inline void ProcessVec1VfDnLine(const LocalTensor<T2>& dstTensor, const LocalTensor<T>& expSumTensor,
                                           const LocalTensor<T>& maxTensor, const LocalTensor<T>& srcTensor,
                                           const LocalTensor<T>& expMaxTensor, const uint32_t rowStride,
                                           const uint32_t validColCount, const T scale, const T minValue,
                                           const int64_t maskLine)
{
    __ubuf__ T2* pOutBuf = (__ubuf__ T2*)dstTensor.GetPhyAddr();
    __ubuf__ float* scoreBuf = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ float* maxRescaleBuf = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float* runningSumBuf = (__ubuf__ T*)expSumTensor.GetPhyAddr();
    __ubuf__ float* runningMaxBuf = (__ubuf__ T*)maxTensor.GetPhyAddr();

    // 两段等长布局：part0 = 16*ceil(actS2/32)（16 对齐，与 cube 切点一致——fixpipe fragment 粒度要求），
    // 第二段物理列固定 s2Base/2+GAP。
    const uint16_t part0 = static_cast<uint16_t>(((validColCount + 31U) >> 5) << 4);
    ProcessVec1DnLineVF<T, T2, NEED_MASK, tileCols>(pOutBuf, scoreBuf, maxRescaleBuf, runningSumBuf, runningMaxBuf,
                                                    rowStride, validColCount, scale, minValue, maskLine, part0);
}

} // namespace FlashAttnKernel
#endif // FLASH_ATTN_ATTN_SOFTMAX_DN_BN1S1S2_VF_H_
