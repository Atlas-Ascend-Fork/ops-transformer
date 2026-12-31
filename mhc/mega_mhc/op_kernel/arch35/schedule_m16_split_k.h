/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_M16_SPLIT_K_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_M16_SPLIT_K_H

#include "m16_split_k/cube.h"
#include "m16_split_k/producer.h"
#include "m16_split_k/epilogue.h"

namespace MegaMhc::Schedule::M16SplitK {

template <typename FnT, bool TwoParts, bool Compact, bool WithMid, bool SkipRms0, bool CompiledWidth>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR residual, GM_ADDR postMix, GM_ADDR fn, GM_ADDR mixScales,
                           GM_ADDR mixBases, GM_ADDR rmsNorm1Weight, GM_ADDR combResMix, GM_ADDR rmsNorm0Weight,
                           GM_ADDR rmsNormMidWeight, GM_ADDR newResidual, GM_ADDR newPostMix, GM_ADDR newCombResMix,
                           GM_ADDR y, GM_ADDR yQuant, GM_ADDR yScale, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    AscendC::GlobalTensor<uint64_t> desc;
    desc.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(tilingGM));
    AscendC::DataCachePreload(desc, static_cast<int64_t>(0));
    AscendC::TPipe pipe;
    const auto* t = reinterpret_cast<__gm__ const MegaMhcTilingData*>(tilingGM);
    if ASCEND_IS_AIC {
        Cube<TwoParts, Compact, AscendC::IsSameType<FnT, bfloat16_t>::value, WithMid> cube;
        cube.Run(residual, newResidual, fn, t);
    }
    if ASCEND_IS_AIV {
        auto* scratch = AscendC::GetUserWorkspace(workspaceGM);
        VectorEvents events;
        Producer<FnT, TwoParts, Compact, WithMid, SkipRms0> producer;
        producer.Init(x, postMix, combResMix, rmsNorm0Weight, rmsNormMidWeight, newResidual, fn, scratch, t);
        Epilogue<Compact, Compact && !WithMid, CompiledWidth> epilogue;
        epilogue.Init(newResidual, mixScales, mixBases, rmsNorm1Weight, newPostMix, newCombResMix, y, yQuant, yScale,
                      scratch, t);
        producer.Prepare(events);
        epilogue.IssuePersistentWeightsLoad(events);
        if constexpr (Compact && !WithMid) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE_ALL_AIV, PIPE_MTE2>(X2_GM_MTE3_TO_MTE2_FLAG);
        }
        epilogue.PreloadFirstTokenNewResidual(events);
        producer.Publish(events);
        epilogue.Process(events);
    }
}

} // namespace MegaMhc::Schedule::M16SplitK

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_ARCH35_SCHEDULE_M16_SPLIT_K_H
