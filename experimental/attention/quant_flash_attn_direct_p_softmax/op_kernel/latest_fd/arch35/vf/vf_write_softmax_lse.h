/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CRA_LFD_VF_WRITE_SOFTMAX_LSE_H_
#define CRA_LFD_VF_WRITE_SOFTMAX_LSE_H_

#include "kernel_tensor.h"

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;
namespace QfaVectorApi {

using namespace AscendC;
using namespace AscendC::Reg;

// clang-format off
// LSE：lse = k0*ln2 + ln(rowSum)。
//   k0     : 行块恒定的指数基准（half，block 层 accMaxUB_ 缓冲，行块首个 subLoop 写入）
//   rowSum : 该行块全部 S2 列的 exp2(x − k0) 之和（fp32，block 层 rowSumUB_ 缓冲，与 OutVec2 的除数同源）
//   退化行 : rowSum <= 0（空集/全部下溢）时 s_safe = 1 ⇒ lse = k0*ln2
// p_scale 在 exp 之后、行和累加与量化之前乘入 P（仅 p != 1 的模板实例），rowSum 天然带 p 因子，lse 即含 ln(p)。
// 一次处理 64 行（本 AIV 半区）；rowNum 由 block 层按 per-batch 有效行数截断。
// clang-format on

__simd_vf__ inline void VfWriteSoftmaxLse(__ubuf__ float* lseBuf, __ubuf__ float* rowSumBuf, __ubuf__ half* kBuf)
{
    constexpr float kLn2F = 0.6931471805599453f;
    static constexpr CastTrait kTraitH2F = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};
    MaskReg pregAllF = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregAllH = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregValid;
    RegTensor<half> vregK;
    RegTensor<half> vregZero;
    RegTensor<half> vregSpread;
    RegTensor<half> vregOddLane;
    RegTensor<float> vregSum;
    RegTensor<float> vregKf;
    RegTensor<float> vregLn2;
    RegTensor<float> vregLse;
    RegTensor<float> vregOne;
    LoadAlign(vregK, kBuf); // 128 half：本行块 64 行有效，其余为缓冲内残留
    LoadAlign(vregSum, rowSumBuf);
    // [RegBase-native] f16->f32 拓宽的 RegLayout::ZERO 取偶 lane（输出 lane i <- 源 half lane 2i），
    // 故先把 k[i] 放到偶 lane 2i（与 vf 内 int32 拓宽做法相同），再 Cast 得 64 个 k。
    Duplicate(vregZero, static_cast<half>(0.0f), pregAllH);
    Interleave<half>(vregSpread, vregOddLane, vregK, vregZero); // vregSpread[2i] = k[i]
    Cast<float, half, kTraitH2F>(vregKf, vregSpread, pregAllF); // 偶 lane -> 64 个 float k
    Duplicate(vregLn2, kLn2F, pregAllF);
    Mul(vregKf, vregKf, vregLn2, pregAllF); // k0 * ln2
    Duplicate(vregOne, 1.0f, pregAllF);
    Compares<float, CMPMODE::GT>(pregValid, vregSum, 0.0f, pregAllF);
    Select(vregSum, vregSum, vregOne, pregValid); // mask=1（正）取 src0，退化行取 1
    Ln(vregLse, vregSum, pregAllF);
    Add(vregLse, vregLse, vregKf, pregAllF);
    StoreAlign(lseBuf, vregLse, pregAllF);
}

/* @brief wrapper：[LSE] 64 行 lse 计算（LocalTensor + 缓冲元素偏移） */
__aicore__ inline void WriteSoftmaxLse(const LocalTensor<float>& lseUB, const LocalTensor<float>& rowSumUB,
                                       uint32_t rowSumElem, const LocalTensor<half>& accMaxUB, uint32_t accMaxElem)
{
    __ubuf__ float* lse = reinterpret_cast<__ubuf__ float*>(lseUB.GetPhyAddr());
    __ubuf__ float* rsm = reinterpret_cast<__ubuf__ float*>(rowSumUB.GetPhyAddr()) + rowSumElem;
    __ubuf__ half* accK = reinterpret_cast<__ubuf__ half*>(accMaxUB.GetPhyAddr()) + accMaxElem;
    VfWriteSoftmaxLse(lse, rsm, accK);
}
} // namespace QfaVectorApi
} // namespace CraLatestFdKernel

#endif
