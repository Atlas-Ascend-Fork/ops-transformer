/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RING_ATTENTION_UPDATE_NORMALIZE_H
#define RING_ATTENTION_UPDATE_NORMALIZE_H

#include "kernel_operator.h"

namespace RingAttentionUpdate {
__aicore__ inline void Normalize(AscendC::LocalTensor<float> prev, AscendC::LocalTensor<float> cur,
                                 AscendC::LocalTensor<float> sum, AscendC::LocalTensor<float> rowMax,
                                 AscendC::LocalTensor<float> scratch, AscendC::LocalTensor<float> tmp, uint32_t count)
{
    using namespace AscendC;
    // FA uses -FLT_MAX for fully masked rows. Saturate only their overflowing
    // sum to FLT_MAX, keeping all finite sums and ordinary rows unchanged.
    constexpr float faSentinel = 0x1.fffffep127f;
    // Both layouts round the work buffer to whole FP32 vector repeats.
    constexpr uint64_t lanes = 64;
    const uint8_t repeats = count / lanes;
    const BinaryRepeatParams binary = {1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unary = {1, 1, 8, 8};
    auto mask = scratch[count].ReinterpretCast<uint8_t>();
    Add(sum, prev, cur, lanes, repeats, binary);
    Duplicate(scratch, 1.0f, lanes, repeats, 1, 8);
    PipeBarrier<PIPE_V>();
    // Leave headroom both for addition and for the reciprocal used by division.
    constexpr float safeSum = 0x1p125f;
    Mins(tmp, sum, faSentinel, lanes, repeats, unary);
    CompareScalar(mask, sum, safeSum, CMPMODE::LE, lanes, repeats, unary);
    PipeBarrier<PIPE_V>();
    Select(scratch, mask, scratch, 0.125f, SELMODE::VSEL_TENSOR_SCALAR_MODE, lanes, repeats, binary);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, rowMax, -faSentinel, CMPMODE::EQ, lanes, repeats, unary);
    Mul(prev, prev, scratch, lanes, repeats, binary);
    Mul(cur, cur, scratch, lanes, repeats, binary);
    PipeBarrier<PIPE_V>();
    // Restore the FA sum before writeback so the next valid block never sees inf * 0.
    Select(sum, mask, tmp, sum, SELMODE::VSEL_TENSOR_TENSOR_MODE, lanes, repeats, binary);
    Add(scratch, prev, cur, lanes, repeats, binary);
    PipeBarrier<PIPE_V>();
    // Both weights remain zero for a fully masked row.
    Maxs(scratch, scratch, 0x1p-126f, lanes, repeats, unary);
    PipeBarrier<PIPE_V>();
    Div(prev, prev, scratch, lanes, repeats, binary);
    Div(cur, cur, scratch, lanes, repeats, binary);
    PipeBarrier<PIPE_V>();
}
} // namespace RingAttentionUpdate
#endif
