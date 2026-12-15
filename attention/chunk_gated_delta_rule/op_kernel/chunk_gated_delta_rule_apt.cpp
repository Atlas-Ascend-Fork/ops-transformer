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
 * \file chunk_gated_delta_rule.cpp
 * \brief
 */

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#include "arch92/chunk_gated_delta_rule_arch92.h"
using namespace ChunkGatedDeltaRuleArch92;
#elif !defined(__NPU_ARCH__) || __NPU_ARCH__ == 3510
#include "arch35/chunk_gated_delta_rule_arch35.h"
using namespace ChunkGatedDeltaRule;
#else
#error "CGDR apt supports only __NPU_ARCH__ 3510, 9201 and 9202; use the legacy entry for other products"
#endif
#include "chunk_gated_delta_rule_tiling_data.h"
#include "chunk_gated_delta_rule_tiling_key.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void chunk_gated_delta_rule(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta,
                                                             GM_ADDR initialState, GM_ADDR seqlens, GM_ADDR gOptional,
                                                             GM_ADDR out, GM_ADDR finalState, GM_ADDR workspaceGM,
                                                             GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(ChunkGatedDeltaRuleTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    const CGDRInitParams initParams{{query, key, value, beta, initialState, seqlens, gOptional, out, finalState},
                                    GetUserWorkspace(workspaceGM)};
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const CGDRInitParams initParams{query, key, value, beta, initialState, seqlens, gOptional, out, finalState};
#endif
    // 将状态类型和 g 是否存在固化为模板参数，移除热循环内的类型判断及无门控场景的 g 搬运。
    if (TILING_KEY_IS(TILING_KEY_CGDR_FP32_STATE_WITH_GAMMA)) {
        CGDR<float, true> op(initParams, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_CGDR_FP32_STATE_NO_GAMMA)) {
        CGDR<float, false> op(initParams, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_CGDR_BF16_STATE_WITH_GAMMA)) {
        CGDR<bfloat16_t, true> op(initParams, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_CGDR_BF16_STATE_NO_GAMMA)) {
        CGDR<bfloat16_t, false> op(initParams, tilingData);
        op.Process();
    }
}
