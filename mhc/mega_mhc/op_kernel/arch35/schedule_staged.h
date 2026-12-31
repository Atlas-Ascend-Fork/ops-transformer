/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_STAGED_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_STAGED_H

#include "mega_mhc_common.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

// Modes 0/2 share flags: use distinct IDs and avoid SyncAll's reserved IDs 11..14.
// Existing transfer credits use the independent mode-4 flag space.
constexpr uint16_t kMkRowsReadyFlag = 8U;
constexpr uint16_t kMkCubeReadyFlag = 9U;
constexpr uint16_t kMkProjectionReadyFlag = 10U;
constexpr uint16_t kMkWaveCubeReadyFlagBase = 4U;

struct MkHandoff {
    __aicore__ inline static void WaitRows()
    {
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<0, PIPE_MTE3>(kMkRowsReadyFlag);
            CrossCoreWaitFlag<0, PIPE_MTE2>(kMkRowsReadyFlag);
        }
    }

    __aicore__ inline static void WaitProjection()
    {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(kMkCubeReadyFlag);
        }
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag<2, PIPE_MTE3>(kMkCubeReadyFlag);
            CrossCoreSetFlag<0, PIPE_MTE3>(kMkProjectionReadyFlag);
            CrossCoreWaitFlag<0, PIPE_MTE2>(kMkProjectionReadyFlag);
        }
    }
};

template <typename Handoff, typename ProducerFn, typename ProjectionFn, typename EpilogueFn>
__aicore__ inline void RunStages(ProducerFn&& producer, ProjectionFn&& projection, EpilogueFn&& epilogue)
{
    producer();
    Handoff::WaitRows();
    projection();
    Handoff::WaitProjection();
    epilogue();
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_STAGED_H
