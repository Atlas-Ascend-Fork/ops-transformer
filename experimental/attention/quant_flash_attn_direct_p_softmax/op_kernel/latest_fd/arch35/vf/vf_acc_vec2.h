/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CRA_LFD_VF_ACC_VEC2_H_
#define CRA_LFD_VF_ACC_VEC2_H_

#include "kernel_tensor.h"

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;
namespace QfaVectorApi {

using namespace AscendC;
using namespace AscendC::Reg;

/* @brief V2 累加：o_acc = o_acc * factor + pv（逐行）
 *        factor 是跨 S2 块的 2^(K_prev - K_cur)（V1
 * 在 task 末个 subLoop 算好后由 block 层传入）；
 *        本行块首个 S2 块由 C2 的 Fixpipe
 * 直接写 acc，不进本函数。
 */
__simd_vf__ inline void VfAccVec2(__ubuf__ float* accBuf, __ubuf__ float* pvBuf, __ubuf__ float* factorBuf,
                                  uint32_t dSize, uint16_t colVlNum, uint16_t rowNum)
{
    constexpr uint32_t kFloatPerVl = 64U; // VL(256B) / sizeof(float)
    RegTensor<float> vregPv, vregAcc, vregFactor;
    MaskReg pregAllF = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t row = 0U; row < rowNum; ++row) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vregFactor, factorBuf + row);
        __ubuf__ float* pAccRow = accBuf + static_cast<uint32_t>(row) * dSize;
        __ubuf__ float* pPvRow = pvBuf + static_cast<uint32_t>(row) * dSize;
        for (uint16_t v = 0U; v < colVlNum; ++v) {
            const uint32_t off = static_cast<uint32_t>(v) * kFloatPerVl;
            LoadAlign(vregPv, pPvRow + off);
            LoadAlign(vregAcc, pAccRow + off);
            Mul(vregAcc, vregAcc, vregFactor, pregAllF);
            Add(vregAcc, vregAcc, vregPv, pregAllF);
            StoreAlign(pAccRow + off, vregAcc, pregAllF);
        }
    }
}

/* @brief wrapper：V2 累加（LocalTensor -> 指针 + 缓冲偏移） */
__aicore__ inline void AccVec2(const LocalTensor<float>& accUB, const LocalTensor<float>& pvUB,
                               const LocalTensor<float>& factorUB, uint32_t pvElem, uint32_t factorElem, uint32_t dSize,
                               uint16_t rowNum)
{
    __ubuf__ float* acc = reinterpret_cast<__ubuf__ float*>(accUB.GetPhyAddr());
    __ubuf__ float* pv = reinterpret_cast<__ubuf__ float*>(pvUB.GetPhyAddr()) + pvElem;
    __ubuf__ float* fac = reinterpret_cast<__ubuf__ float*>(factorUB.GetPhyAddr()) + factorElem;
    VfAccVec2(acc, pv, fac, dSize, static_cast<uint16_t>(dSize / 64U), rowNum);
}
} // namespace QfaVectorApi
} // namespace CraLatestFdKernel

#endif
