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
 * \file recurrent_gated_delta_rule_apt.cpp
 * \brief
 */
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#define RGDR_ARCH92
#include "arch92/recurrent_gated_delta_rule_arch92.h"
#else
#include "arch35/recurrent_gated_delta_rule_arch35.h"
#endif
#include "recurrent_gated_delta_rule_tiling_data.h"
#include "recurrent_gated_delta_rule_apt_tiling_key.h"

using namespace AscendC;
using namespace matmul;
using namespace RecurrentGatedDeltaRule;

template <bool STATE_IS_FP32>
__global__ __aicore__ void recurrent_gated_delta_rule(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta,
                                                      GM_ADDR state, GM_ADDR cuSeqlens, GM_ADDR ssmStateIndices,
                                                      GM_ADDR g, GM_ADDR gk, GM_ADDR numAcceptedTokens, GM_ADDR out,
                                                      GM_ADDR stateOut, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
#ifdef RGDR_ARCH92
    AscendC::InitSocState();
#else
    TPipe pipe;
#endif
    REGISTER_TILING_DEFAULT(RecurrentGatedDeltaRuleTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    const RGDRInitParams initParams{
        query, key, value, g, gk, beta, state, cuSeqlens, ssmStateIndices, numAcceptedTokens, out, stateOut};
    using StateType = typename AscendC::Conditional<STATE_IS_FP32, float, bfloat16_t>::type;
#ifdef RGDR_ARCH92
    RecurrentGatedDeltaRuleKernel<bfloat16_t, bfloat16_t, StateType> op(&tilingData);
    op.Init(initParams);
#else
    RGDR<bfloat16_t, bfloat16_t, StateType> op(&tilingData);
    op.Init(initParams, &pipe);
#endif
    op.Process();
}
