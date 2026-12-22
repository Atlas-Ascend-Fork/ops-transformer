/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "chunk_kda_fwd_prepare_vector.h"
#include "chunk_kda_fwd_prepare_cube.h"
#include "chunk_kda_fwd_prepare_128.h"
namespace KdaPrepare::Arch22 {
template <typename GateT, typename BetaT, uint32_t Gate>
__aicore__ inline void RunPrepare64GateMode(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
{
    RunPrepare64<Gate, GateT, BetaT>(args, pipe);
}

template <typename T, typename GateT, typename BetaT, uint32_t C>
__aicore__ inline void RunPrepare(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
{
    if constexpr (C == 128 || std::is_same<T, half>::value) {
        ChunkKdaFwdPrepareRows<T, GateT, BetaT, C> stage(args, pipe);
        stage.Process();
    } else {
        if (!args.tiling.useGateInKernel) {
            RunPrepare64GateMode<GateT, BetaT, 0>(args, pipe);
        } else if (args.tiling.safeGate) {
            RunPrepare64GateMode<GateT, BetaT, 2>(args, pipe);
        } else {
            RunPrepare64GateMode<GateT, BetaT, 1>(args, pipe);
        }
    }
}
} // namespace KdaPrepare::Arch22
