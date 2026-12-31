/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_EP_COMBINE_LOCAL_REDUCE_SIMT_H
#define MOE_EP_COMBINE_LOCAL_REDUCE_SIMT_H

#if defined(ENABLE_MOE_EP_COMBINE_KERNEL)
#include "simt_api/asc_simt.h"

namespace MoeEpLocalReduceSimt {
constexpr uint32_t WEIGHT_THREADS = 256U;

// Each thread owns an entire group, including its padding. Read the original dispatch order:
// the descriptor VF may later permute a pair of X rows in a private bank.
__simt_vf__ __aicore__ LAUNCH_BOUND(WEIGHT_THREADS) inline void PackPlanWeights(
    __gm__ uint32_t* weights, __ubuf__ uint32_t* ends, __ubuf__ uint32_t* rows, __ubuf__ uint32_t* topk,
    __ubuf__ uint32_t* packed, uint32_t firstMember, uint32_t groups, uint32_t pitch)
{
    for (uint32_t g = threadIdx.x; g < groups; g += WEIGHT_THREADS) {
        const uint32_t begin = g == 0U ? 0U : ends[g - 1U] - firstMember;
        const uint32_t end = ends[g] - firstMember;
        auto dst = packed + g * pitch;
        for (uint32_t k = 0U; k < pitch; ++k) {
            dst[k] = 0U;
        }
        for (uint32_t m = begin; m < end; ++m) {
            // Match the SIMD scatter bound, including the final aligned row.
            const uint32_t k = topk[m];
            dst[k < pitch ? k : pitch - 1U] = weights[rows[m]];
        }
    }
}
} // namespace MoeEpLocalReduceSimt
#endif
#endif // MOE_EP_COMBINE_LOCAL_REDUCE_SIMT_H
