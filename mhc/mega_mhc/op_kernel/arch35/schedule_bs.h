/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_BS_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_BS_H

#include "schedule_staged.h"
#include "projection.h"
#include "producer.h"
#include "epilogue.h"

namespace MegaMhc::Schedule {
using namespace AscendC;

// A BS pair owns complete K rows. Mid has drained its stores before the paired READY signals.
template <bool WITH_MID>
struct BsHandoff {
    static constexpr uint16_t kCubeReady = 9U;

    __aicore__ inline static void WaitRows()
    {
        if constexpr (!WITH_MID) {
            if ASCEND_IS_AIV {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    __aicore__ inline static void WaitProjection()
    {
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<2, PIPE_FIX>(kCubeReady);
        }
        if ASCEND_IS_AIV {
            if constexpr (WITH_MID) {
                CrossCoreWaitFlag<2, PIPE_MTE2>(kCubeReady);
            } else {
                // The same AIV must finish writing its RMS partial before it can reload the row.
                CrossCoreWaitFlag<2, PIPE_MTE3>(kCubeReady);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};

// Projection and readout must agree on whether K partials occupy separate planes.
template <typename T, bool WITH_MID, bool USE_HF32, bool WITH_RMS0, typename PartialStore>
__aicore__ inline void RunBsStages(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    using StageTransfer = Transfer::StagePolicyT<WITH_MID ? kWithMidProjectionTransport : kNoMidProjectionTransport>;
    static_assert(!PartialStore::kCompact || (!WITH_MID && USE_HF32));
    RunStages<BsHandoff<WITH_MID>>(
        [&]() __aicore__ {
            TPipe pipe;
            if constexpr (WITH_MID) {
                RunPrefetchedWithMidProducer<T, true, WITH_RMS0>(tensors, tiling, &pipe);
            } else {
                RunBsNoMidProducer<T, WITH_RMS0>(tensors, tiling, &pipe);
            }
            pipe.Destroy();
        },
        [&]() __aicore__ {
            TPipe pipe;
            RunProjectionSchedule<T, StageTransfer, USE_HF32, false, NoWavePipeline, true, PartialStore>(tensors,
                                                                                                         tiling, &pipe);
            pipe.Destroy();
        },
        [&]() __aicore__ {
            TPipe pipe;
            if constexpr (WITH_MID) {
                RunEpilogue<T, true>(tensors, tiling, &pipe);
            } else if constexpr (PartialStore::kCompact) {
                if (tiling.bsEpilogueBatch != 0U) {
                    RunBsOwnedEpilogue<T, true, true>(tensors, tiling, &pipe, tiling.bsEpilogueBatch);
                } else {
                    RunBsOwnedEpilogue<T, true>(tensors, tiling, &pipe);
                }
            } else {
                RunBsOwnedEpilogue<T>(tensors, tiling, &pipe);
            }
            pipe.Destroy();
        });
}

template <typename T, bool WITH_MID, bool USE_HF32, bool WITH_RMS0>
__aicore__ inline void RunBsSchedule(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling)
{
    if constexpr (!WITH_MID && USE_HF32) {
        if (tiling.compactPartials != 0U) {
            RunBsStages<T, WITH_MID, USE_HF32, WITH_RMS0, CompactPartials>(tensors, tiling);
            return;
        }
    }
    RunBsStages<T, WITH_MID, USE_HF32, WITH_RMS0, SeparatePartials>(tensors, tiling);
}

} // namespace MegaMhc::Schedule

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_SCHEDULE_BS_H
