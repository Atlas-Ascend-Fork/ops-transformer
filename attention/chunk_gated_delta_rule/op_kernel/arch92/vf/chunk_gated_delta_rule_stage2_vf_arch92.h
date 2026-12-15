/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "basic_api/kernel_tensor.h"
#include "../../arch35/vf/chunk_gated_delta_rule_stage2_vf.h"

namespace ChunkGatedDeltaRuleArch92 {
using namespace AscendC;
using namespace Reg;

/*
 * A6 local-state update: count=valueTileRows*128, physical row-major FP32.
 * valueTileRows is 64 for Dv-split tasks, otherwise the original physical 128.
 * FP32-state products arrive directly in Stage and use this two-pass fallback.
 * BF16-state products use the shared register-widen/update/publish VF below.
 * Keep the separate Mul then Add: do not fuse into one FMA.
 */
using ChunkGatedDeltaRule::UpdateFp32StateByExpVF;

// Shared BF16-state path, for both Dv-split rows64 and unsplit rows128.
// The Cube has already rounded delta to BF16
// in its existing FIX -> UB boundary. Widen directly into a register instead
// of materializing an FP32 delta in Stage. Keep Mul THEN Add, FP32 state,
// and the original CAST_RINT publication boundary; never use MulAddDst here.
// deltaAddr is the separate staging area, NOT the Stage used by stateZnAddr.
// FP32 delta aliases Stage and must retain the legacy two-pass update/publish.
template <uint16_t stateRows, bool publishNz>
__simd_vf__ inline void UpdateBf16DeltaStateVF(__ubuf__ float* stateAddr, __ubuf__ bfloat16_t* deltaAddr,
                                               __ubuf__ bfloat16_t* stateZnAddr, __ubuf__ float* gCumLastAddr)
{
    constexpr uint16_t stateCols = 128;
    constexpr uint16_t elementsPerRepeat = VECTOR_REG_WIDTH / sizeof(float);
    constexpr uint16_t elementsPerBlock = 32 / sizeof(bfloat16_t);
    static_assert(stateRows == 64 || stateRows == 128, "state fusion supports split and unsplit physical rows");
    static_assert(elementsPerRepeat == 64, "state fusion requires 64 FP32 register lanes");
    static constexpr CastTrait widenDelta = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                             RoundMode::UNKNOWN};
    static constexpr CastTrait publishState = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                               RoundMode::CAST_RINT};
    RegTensor<float> stateReg, deltaReg, scaleReg;
    RegTensor<bfloat16_t> deltaBf16Reg, stateBf16Reg;
    RegTensor<uint16_t> packedStateReg;
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    uint32_t packedCount = elementsPerRepeat;
    MaskReg packedMask = UpdateMask<uint16_t>(packedCount);
    DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, gCumLastAddr);
    Exp<float, MaskMergeMode::ZEROING>(scaleReg, scaleReg, fullMask);

    for (uint16_t row = 0; row < stateRows; ++row) {
        for (uint16_t repeat = 0; repeat < stateCols / elementsPerRepeat; ++repeat) {
            const uint32_t featureBegin = static_cast<uint32_t>(repeat) * elementsPerRepeat;
            const uint32_t offset = static_cast<uint32_t>(row) * stateCols + featureBegin;
            LoadAlign(stateReg, stateAddr + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(deltaBf16Reg, deltaAddr + offset);
            Cast<float, bfloat16_t, widenDelta>(deltaReg, deltaBf16Reg, fullMask);
            Mul(stateReg, stateReg, scaleReg, fullMask);
            Add(stateReg, stateReg, deltaReg, fullMask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(stateAddr + offset, stateReg, fullMask);
            if constexpr (publishNz) {
                // Same compact NZ [128/16,stateRows,16] address and conversion
                // as RowMajorFp32ToCompactZnBf16VF, without reloading S_new.
                const uint32_t nzOffset = static_cast<uint32_t>(repeat) * (elementsPerRepeat / elementsPerBlock) *
                                              stateRows * elementsPerBlock +
                                          static_cast<uint32_t>(row) * elementsPerBlock;
                Cast<bfloat16_t, float, publishState>(stateBf16Reg, stateReg, fullMask);
                Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(packedStateReg,
                                                              reinterpret_cast<RegTensor<uint32_t>&>(stateBf16Reg));
                StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY>(
                    reinterpret_cast<__ubuf__ uint16_t*>(stateZnAddr) + nzOffset, packedStateReg, stateRows,
                    packedMask);
            }
        }
    }
}

} // namespace ChunkGatedDeltaRuleArch92
