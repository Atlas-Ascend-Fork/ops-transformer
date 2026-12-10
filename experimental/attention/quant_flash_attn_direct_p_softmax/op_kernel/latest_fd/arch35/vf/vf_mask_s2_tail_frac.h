/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CRA_LFD_VF_MASK_S2_TAIL_FRAC_H_
#define CRA_LFD_VF_MASK_S2_TAIL_FRAC_H_

#include "kernel_tensor.h"

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;
namespace QfaVectorApi {

using namespace AscendC;
using namespace AscendC::Reg;

/* @brief [S2 泛化] 边界分形尾列掩码：把 16 列分形（1024 half = 8 x 128-lane 段）中
 *        lane%16
 * ∈ [remCols, 15] 的 lane 全部替换为 -65504（exp 精确下溢成 0）。
 *        用 Select 而非
 * Mul/Add：无效列可能是
 * +/-inf/NaN，任何算术都会传播成 NaN。
 *        须在 VF 内完成：block 层预写 UB 后 VF LoadAlign
 * 不保证同序可见（arch35
 * RegBase）。
 *        laneIdxUb 是 block 层预置常量表：8 组 [0..15]（与 S 的 16 列 fractal
 * 列序一致）。
 */
__simd_vf__ inline void VfMaskS2TailFrac(__ubuf__ half* sFrac, __ubuf__ half* laneIdxUb, uint16_t remCols)
{
    constexpr uint32_t kSegElem = 128U; // 一个向量寄存器 = 128 half
    constexpr uint32_t kSegNum = 8U;    // 1024 half / 128
    constexpr half kMaskSentinel = static_cast<half>(-65504.0f);
    MaskReg pregAllH = CreateMask<half, MaskPattern::ALL>();
    MaskReg pregInvalid;
    RegTensor<half> vregLane;
    RegTensor<half> vregSentinel;
    Duplicate(vregSentinel, kMaskSentinel);
    LoadAlign(vregLane, laneIdxUb); // lane 0..15 x8
    Compares<half, CMPMODE::GE>(pregInvalid, vregLane, static_cast<half>(remCols), pregAllH);
    for (uint32_t g = 0U; g < kSegNum; ++g) {
        RegTensor<half> vregS;
        RegTensor<half> vregOut;
        LoadAlign(vregS, sFrac + g * kSegElem);
        Select(vregOut, vregSentinel, vregS, pregInvalid);
        StoreAlign(sFrac + g * kSegElem, vregOut, pregAllH);
    }
}

/* @brief wrapper：边界分形掩码（LocalTensor + 元素偏移 + lane 表） */
__aicore__ inline void MaskS2TailFrac(const LocalTensor<half>& sFracUB, uint32_t offset,
                                      const LocalTensor<half>& laneIdxUB, uint16_t remCols)
{
    __ubuf__ half* sFrac = reinterpret_cast<__ubuf__ half*>(sFracUB.GetPhyAddr()) + offset;
    __ubuf__ half* laneIdx = reinterpret_cast<__ubuf__ half*>(laneIdxUB.GetPhyAddr());
    VfMaskS2TailFrac(sFrac, laneIdx, remCols);
}
} // namespace QfaVectorApi
} // namespace CraLatestFdKernel

#endif
