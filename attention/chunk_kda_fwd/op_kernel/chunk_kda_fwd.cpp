/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "chunk_kda_fwd_struct.h"
#include "chunk_kda_fwd_tiling_key.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "arch35/chunk_kda_pipeline.h"
namespace KdaPlatform = KdaForward::Arch35;
#else
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#include "arch22/chunk_kda_pipeline.h"
namespace KdaPlatform = KdaForward::Arch22;
#endif

template <uint32_t CHUNK_SIZE>
__global__ __aicore__ void chunk_kda_fwd(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR a_log,
                                         GM_ADDR dt_bias, GM_ADDR initial_state, GM_ADDR cu_seqlens,
                                         GM_ADDR chunk_indices, GM_ADDR attn_out, GM_ADDR final_state, GM_ADDR gk,
                                         GM_ADDR aqk, GM_ADDR akk, GM_ADDR w, GM_ADDR u, GM_ADDR qg, GM_ADDR kg,
                                         GM_ADDR v_new, GM_ADDR h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(ChunkKdaFwdTilingData, tilingData, tiling);
    const KdaForward::KernelArgs args{q,          k,
                                      v,          g,
                                      beta,       a_log,
                                      dt_bias,    initial_state,
                                      cu_seqlens, chunk_indices,
                                      attn_out,   final_state,
                                      gk,         aqk,
                                      akk,        w,
                                      u,          qg,
                                      kg,         v_new,
                                      h,          AscendC::GetUserWorkspace(workspace)};
    KdaPlatform::Run<DTYPE_Q, DTYPE_G, DTYPE_BETA, CHUNK_SIZE>(args, tilingData);
}
