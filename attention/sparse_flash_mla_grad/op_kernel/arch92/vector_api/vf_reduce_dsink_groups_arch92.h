/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef VF_REDUCE_DSINK_GROUPS_ARCH92_H
#define VF_REDUCE_DSINK_GROUPS_ARCH92_H

#include "kernel_operator.h"
#include "../sparse_flash_mla_grad_tiling_data_regbase_arch92.h"

namespace AscendC {
using optiling::smlag::DSINK_GROUP_HEADS;

#ifndef __CCE_KT_TEST__
template <bool compensate>
__simd_vf__ inline void SumDsinkRowsVF(uint64_t dst, uint64_t src, uint16_t rows, uint16_t heads)
{
    using namespace Reg;
    uint32_t count = heads;
    MaskReg mask = UpdateMask<float>(count);
    RegTensor<float> sum, value, next, error, delta, left, right;
    Duplicate(sum, 0);
    Duplicate(error, 0);
    for (uint16_t row = 0; row < rows; ++row) {
        LoadAlign(value, ((__ubuf__ float*&)src) + row * DSINK_GROUP_HEADS);
        if constexpr (compensate) {
            // TwoSum recovers the rounding residual even when the new term dominates.
            Add(next, sum, value, mask);
            Sub(delta, next, sum, mask);
            Sub(left, next, delta, mask);
            Sub(left, sum, left, mask);
            Sub(right, value, delta, mask);
            Add(left, left, right, mask);
            Add(error, error, left, mask);
            Adds(sum, next, 0.0f, mask);
        } else {
            Add(sum, sum, value, mask);
        }
    }
    if constexpr (compensate) {
        Add(sum, sum, error, mask);
    }
    StoreAlign<float>(((__ubuf__ float*&)dst), sum, mask);
}
#endif

template <bool compensate>
__aicore__ inline void SumDsinkRows(LocalTensor<float> dst, LocalTensor<float> src, uint16_t rows,
                                    uint16_t heads = DSINK_GROUP_HEADS)
{
#ifdef __CCE_KT_TEST__
    for (uint16_t h = 0; h < heads; ++h) {
        float sum = 0, error = 0;
        for (uint16_t row = 0; row < rows; ++row) {
            const float value = src.GetValue(row * DSINK_GROUP_HEADS + h);
            const float next = sum + value;
            if constexpr (compensate) {
                const float delta = next - sum;
                error += (sum - (next - delta)) + (value - delta);
            }
            sum = next;
        }
        dst.SetValue(h, compensate ? sum + error : sum);
    }
#else
    SumDsinkRowsVF<compensate>(dst.GetPhyAddr(), src.GetPhyAddr(), rows, heads);
#endif
}

__aicore__ inline void ReduceSparseDsinks(GlobalTensor<float>& workspace, GlobalTensor<float>& output, uint16_t cores,
                                          uint16_t heads, TQue<QuePosition::VECIN, 1>& in,
                                          TQue<QuePosition::VECOUT, 1>& out)
{
    // Packed [core, head] in GM. DataCopyPad rounds each UB row up to a 32-byte
    // block, then skips dstStride blocks to give the VF a fixed 64-float pitch.
    constexpr uint32_t rowBlocks = DSINK_GROUP_HEADS * sizeof(float) / 32;
    const uint32_t bytes = heads * sizeof(float);
    const DataCopyExtParams copy{cores, bytes, 0, rowBlocks - (bytes + 31) / 32, 0};
    auto partials = in.AllocTensor<float>();
    DataCopyPad(partials, workspace, copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
    in.EnQue(partials);
    partials = in.DeQue<float>();
    auto result = out.AllocTensor<float>();
    SumDsinkRows<false>(result, partials, cores, heads);
    in.FreeTensor(partials);
    out.EnQue(result);
    result = out.DeQue<float>();
    DataCopyPad(output, result, {1, bytes, 0, 0, 0});
    out.FreeTensor(result);
}

__aicore__ inline void ReduceDsinkGroups(GlobalTensor<float>& workspace, GlobalTensor<float>& output, uint16_t cores,
                                         TQue<QuePosition::VECIN, 1>& in, TQue<QuePosition::VECOUT, 1>& out,
                                         LocalTensor<float> groupSums)
{
    constexpr uint16_t groups = optiling::smlag::DSINK_GROUPS;
    constexpr uint16_t rowBlocks = DSINK_GROUP_HEADS * sizeof(float) / 32;
    // GM is [core, group, head]. Each DMA gathers one group in the original core order.
    const DataCopyParams copy{cores, rowBlocks, (groups - 1) * rowBlocks, 0};
    for (uint16_t group = 0; group < groups; ++group) {
        auto partials = in.AllocTensor<float>();
        DataCopy(partials, workspace[group * DSINK_GROUP_HEADS], copy);
        in.EnQue(partials);
        partials = in.DeQue<float>();
        SumDsinkRows<false>(groupSums[group * DSINK_GROUP_HEADS], partials, cores);
        in.FreeTensor(partials);
    }
    PipeBarrier<PIPE_V>();
    auto result = out.AllocTensor<float>();
    SumDsinkRows<true>(result, groupSums, groups);
    out.EnQue(result);
    result = out.DeQue<float>();
    DataCopy(output, result, DSINK_GROUP_HEADS);
    out.FreeTensor(result);
}
} // namespace AscendC

#endif // VF_REDUCE_DSINK_GROUPS_ARCH92_H
