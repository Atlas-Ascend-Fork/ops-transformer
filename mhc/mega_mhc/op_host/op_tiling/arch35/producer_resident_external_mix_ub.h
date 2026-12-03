/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_UB_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_UB_H

#include "mega_mhc_tiling_utils.h"

namespace optiling::mega_mhc::producer_resident_external_mix {
/** Verify the actual padded physical allocations without changing any original tiling field.
 * Input is hOut -> hIn -> y, gamma0's reserved allocation owns gamma1, and each
 * credit is released after x2 and y/FP8/scale MTE3. Coefficients: post[0,4), mix[32,36),
 * padded residual VF reads[64,128); two complete 128-float slots remain reserved.
 */
inline bool VerifyResidentUb(uint64_t availableUb, uint64_t originalProducerPeak, uint64_t projectionPeak,
                             uint64_t waveGatePeak, uint64_t originalPipelinePeak, bool wave,
                             uint64_t quantScratch = 0U)
{
    constexpr uint64_t d = 5120U;
    constexpr uint64_t k = 4U * d;
    const auto alloc = [](uint64_t bytes) { return CalcUbAllocSize(bytes); };
    const uint64_t single = alloc(d * 2U) + alloc(k * 2U) + alloc(d * 4U) + alloc(128U * 4U) + alloc(2U * 4U);
    const uint64_t staged = alloc(2U * d * 2U) + alloc(3U * k * 2U) + alloc(d * 4U) + alloc(256U * 4U) + alloc(2U * 4U);
    const uint64_t waveProducer =
        alloc(2U * d * 2U) + alloc(2U * k * 2U) + alloc(d * 4U) + alloc(256U * 4U) + alloc(2U * 4U);
    const uint64_t simultaneous = wave ? waveProducer + quantScratch + projectionPeak + waveGatePeak : 0U;
    // IDs0..6 are original, independent HardEvent namespaces. Staged input/y
    // credits2/3 and residual credits4/5/6 are MTE3_MTE2; Wave couples4/5.
    // Empty owners consume seeds; every real row replenishes once after both DMA.
    // Gate last readers are independently drained: async3 or synchronous/compact0.
    return single == 72448U && staged == 165120U && waveProducer == 124160U && single + quantScratch <= availableUb &&
           staged + quantScratch <= availableUb && staged + quantScratch == originalProducerPeak &&
           (!wave || (simultaneous == originalPipelinePeak && simultaneous <= availableUb));
}
} // namespace optiling::mega_mhc::producer_resident_external_mix
#endif
