/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MSA_SCORE_OPS_ARCH22_H
#define MSA_SCORE_OPS_ARCH22_H

#include "kernel_operator.h"
#include "../msa_index_score_task.h"

namespace MsaIndexScoreNs {

// Synchronization stays with each consumer so its DMA and Vector overlap is preserved.
template <bool PAD_TO_BLOCK = false>
__aicore__ inline void MsaCopyScoreScales(const AscendC::LocalTensor<float>& dst,
                                          const AscendC::GlobalTensor<float>& src, uint32_t count)
{
    const AscendC::DataCopyExtParams copy{1U, count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    const uint8_t padding = PAD_TO_BLOCK ? static_cast<uint8_t>(MsaAlignUpPow2(count, MSA_FP32_PER_BLOCK) - count) : 0U;
    AscendC::DataCopyPad(dst, src, copy, AscendC::DataCopyPadExtParams<float>{PAD_TO_BLOCK, 0U, padding, 0.0F});
}

// A zero limit preserves the caller's single-instruction Cast policy.
template <uint32_t MAX_ELEMENTS = 0U, class Source>
__aicore__ inline void MsaCastScore(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<Source>& src,
                                    uint32_t elements)
{
    if constexpr (MAX_ELEMENTS == 0U) {
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, elements);
    } else {
        const uint32_t first = MsaMinU32(MAX_ELEMENTS, elements);
        AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, first);
        if (first < elements) {
            AscendC::Cast(dst[first], src[first], AscendC::RoundMode::CAST_NONE, elements - first);
        }
    }
}

template <uint32_t MAX_ELEMENTS = 0U>
__aicore__ inline void MsaMultiplyScore(const AscendC::LocalTensor<float>& data, float scale, uint32_t elements)
{
    if constexpr (MAX_ELEMENTS == 0U) {
        AscendC::Muls(data, data, scale, elements);
    } else {
        const uint32_t first = MsaMinU32(MAX_ELEMENTS, elements);
        AscendC::Muls(data, data, scale, first);
        if (first < elements) {
            auto part = data[first];
            AscendC::Muls(part, part, scale, elements - first);
        }
    }
}

// One K scale per column is shared by every Q row. Fixed-mask callers guarantee full repeats.
template <bool FIXED_MASK = false>
__aicore__ inline void MsaMultiplyScoreColumns(const AscendC::LocalTensor<float>& data,
                                               const AscendC::LocalTensor<float>& scales, uint32_t rows,
                                               uint32_t columns, uint32_t rowStride)
{
    const uint8_t stride = static_cast<uint8_t>(rowStride / MSA_FP32_PER_BLOCK);
    const AscendC::BinaryRepeatParams broadcast(1U, 1U, 1U, stride, stride, 0U);
    if constexpr (FIXED_MASK) {
        AscendC::SetVectorMask<float, AscendC::MaskMode::NORMAL>(MSA_FP32_PER_REPEAT);
    }
    for (uint32_t column = 0U; column < columns; column += MSA_FP32_PER_REPEAT) {
        if constexpr (FIXED_MASK) {
            AscendC::Mul<float, false>(data[column], data[column], scales[column], MSA_FP32_PER_REPEAT,
                                       static_cast<uint8_t>(rows), broadcast);
        } else {
            AscendC::Mul(data[column], data[column], scales[column], MsaMinU32(MSA_FP32_PER_REPEAT, columns - column),
                         static_cast<uint8_t>(rows), broadcast);
        }
    }
    if constexpr (FIXED_MASK) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ResetMask();
    }
}

} // namespace MsaIndexScoreNs

#endif
