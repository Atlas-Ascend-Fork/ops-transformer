/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <stdint.h>
#include "../../fused256_tiles.h"

namespace MegaMhc::Schedule::M16SplitKPaired::config {
inline constexpr int Batch = 128;
inline constexpr int Hidden = 5120;
inline constexpr int Heads = 4;
inline constexpr int Blocks = 32;
inline constexpr int SplitK = Blocks;
inline constexpr int InputWidth = Heads * Hidden;
} // namespace MegaMhc::Schedule::M16SplitKPaired::config

#define MHC_MX_DEVICE __forceinline__ __aicore__
#define MHC_MX_SIMD __simd_callee__ __forceinline__

namespace MegaMhc::Schedule::M16SplitKPaired {
using T = bfloat16_t;
inline constexpr int D = config::Hidden;

constexpr uint16_t PairMode = 4;

template <pipe_t Pipe>
MHC_MX_DEVICE void notify_vectors(int id)
{
    AscendC::CrossCoreSetFlag<PairMode, Pipe>(id);
    AscendC::CrossCoreSetFlag<PairMode, Pipe>(id + 16);
}

template <pipe_t Pipe>
MHC_MX_DEVICE void wait_vectors(int id)
{
    AscendC::CrossCoreWaitFlag<PairMode, Pipe>(id);
    AscendC::CrossCoreWaitFlag<PairMode, Pipe>(id + 16);
}
} // namespace MegaMhc::Schedule::M16SplitKPaired
