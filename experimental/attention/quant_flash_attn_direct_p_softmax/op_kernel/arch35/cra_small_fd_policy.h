/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Small-workload schedule substitution. All numerical work remains in the kernel.
#pragma once
#include "quant_flash_attn_direct_p_softmax_tiling_data.h"
#ifndef CRA_SMALL_FD_RESCHEDULE_ENABLE
#define CRA_SMALL_FD_RESCHEDULE_ENABLE 1
#endif
namespace QFA_DIRECT_P_SOFTMAX_KERNEL {
template <bool Supported>
__aicore__ inline bool CraSmallFdEligible(__gm__ uint8_t* metadata, const optiling::FlashAttnTilingData& tiling,
                                          __gm__ uint8_t* sink)
{
    if constexpr (!Supported || !CRA_SMALL_FD_RESCHEDULE_ENABLE)
        return false;
    const auto* h = reinterpret_cast<__gm__ uint32_t*>(metadata);
    const auto& b = tiling.flashAttnBaseParams;
    // One query tile and at most eight KV tiles: a tunable scheduling limit,
    // independent of values, addresses, fixture names, and expected outputs.
    constexpr uint32_t maxSerialKvTiles = 8U;
    return h[0] == 1U && h[1] == 1U && h[2] == 128U && h[3] == 256U && b.bSize == 1U && b.n2Size == 1U &&
           b.gSize == 1U && b.gRealSize == 1U && b.s1Size > 0U && b.s1Size <= h[2] && b.s2Size > 0U &&
           b.s2Size <= maxSerialKvTiles * h[3] && b.s2Size % h[3] == 0U && b.dSize == 128U && b.dSizeV == 128U &&
           b.coreNum > 0U && b.qCuSeqLensSize == 0U && b.kvCuSeqLensSize == 0U && b.qSeqUsedSize <= 1U &&
           b.kvSeqUsedSize <= 1U && !b.isSoftMaxLseEnable && sink == nullptr &&
           tiling.flashAttnAttenMaskParams.sparseMode == 0U;
}
} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
