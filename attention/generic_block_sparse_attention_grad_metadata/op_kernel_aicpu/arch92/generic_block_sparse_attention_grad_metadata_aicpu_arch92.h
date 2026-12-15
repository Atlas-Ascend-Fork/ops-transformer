/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GSAG_METADATA_AICPU_ARCH92_H
#define GSAG_METADATA_AICPU_ARCH92_H

#include "../generic_block_sparse_attention_grad_metadata_aicpu.h"
#include "gsag_schedule.h"

namespace aicpu {
namespace gsag_meta_arch92 {
inline bool ReadLengths(Tensor* cuTensor, Tensor* usedTensor, bool tnd, int32_t batch, int32_t maxLength,
                        std::vector<int32_t>& lengths)
{
    const auto* cu = cuTensor == nullptr ? nullptr : static_cast<const int64_t*>(cuTensor->GetData());
    const auto* used = usedTensor == nullptr ? nullptr : static_cast<const int32_t*>(usedTensor->GetData());
    if ((tnd && (cu == nullptr || cuTensor->GetDataType() != DT_INT64 ||
                 cuTensor->NumElements() != static_cast<int64_t>(batch) + 1 || cu[0] != 0)) ||
        (used != nullptr && (usedTensor->GetDataType() != DT_INT32 || usedTensor->NumElements() != batch))) {
        return false;
    }
    lengths.resize(batch);
    for (int32_t b = 0; b < batch; ++b) {
        int64_t physical = maxLength;
        if (tnd) {
            if (cu[b + 1] < cu[b]) {
                return false;
            }
            physical = cu[b + 1] - cu[b];
        }
        const int64_t active = used == nullptr ? physical : used[b];
        if (active < 0 || active > physical || active > maxLength) {
            return false;
        }
        lengths[b] = static_cast<int32_t>(active);
    }
    return true;
}

inline bool HasShape(Tensor* tensor, int32_t rank)
{
    return tensor != nullptr && tensor->GetData() != nullptr && tensor->GetTensorShape() != nullptr &&
           tensor->GetTensorShape()->GetDims() == rank;
}

inline uint32_t Compute(CpuKernelContext& ctx)
{
    using namespace gsag::arch92;
    Tensor* indices = ctx.Input(0);
    Tensor* counts = ctx.Input(1);
    Tensor* output = ctx.Output(0);
    if (!HasShape(indices, 4) || !HasShape(counts, 3) || !HasShape(output, 1) || indices->GetDataType() != DT_INT32 ||
        counts->GetDataType() != DT_INT32 || output->GetDataType() != DT_INT32) {
        KERNEL_LOG_ERROR("Invalid arch92 sparse index, count or metadata shape.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    int64_t maxQ = 0, maxKv = 0, qHeads = 0, kvHeads = 0, by = 0, aic = 0, aiv = 0;
    int64_t pattern = 0, bx = 0, mask = 0, headDim = 0;
    std::string layout;
    if (!GetAttrValue(ctx, "max_q_seqlen", maxQ) || !GetAttrValue(ctx, "max_kv_seqlen", maxKv) ||
        !GetAttrValue(ctx, "num_q_heads", qHeads) || !GetAttrValue(ctx, "num_kv_heads", kvHeads) ||
        !GetAttrValue(ctx, "block_shape_y", by) || !GetAttrValue(ctx, "aic_core_num", aic) ||
        !GetAttrValue(ctx, "aiv_core_num", aiv) || !GetAttrValue(ctx, "layout_q", layout) ||
        !GetAttrValue(ctx, "layout_sparse_pattern", pattern) || !GetAttrValue(ctx, "mask_type", mask) ||
        !GetAttrValue(ctx, "block_shape_x", bx) || !GetAttrValue(ctx, "head_dim", headDim)) {
        KERNEL_LOG_ERROR("Missing arch92 scheduling attribute.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto shape = indices->GetTensorShape();
    const int64_t batch = shape->GetDimSize(0);
    const int64_t blocks = shape->GetDimSize(2);
    const int64_t rows = shape->GetDimSize(3);
    const int32_t cores = LogicalCoreCount(aic, aiv);
    const int64_t required = RequiredWords(batch, kvHeads, blocks, by, cores);
    const int64_t capacity = output->GetTensorShape()->GetDimSize(0);
    if (required < 0 || capacity < required || pattern != 1 || mask != 1 || bx != 1 || headDim < 1 || headDim > 128 ||
        kvHeads != shape->GetDimSize(1) || rows <= 0 || rows > INT32_MAX || qHeads <= 0 || qHeads > 128 ||
        qHeads % kvHeads != 0 || maxQ <= 0 || maxQ > INT32_MAX || maxKv <= 0 || maxKv > INT32_MAX ||
        blocks != 1 + (maxKv - 1) / by || (layout != "TND" && layout != "BSND" && layout != "BNSD")) {
        KERNEL_LOG_ERROR("Invalid arch92 scheduling shape or metadata capacity.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
        if (counts->GetTensorShape()->GetDimSize(axis) != shape->GetDimSize(axis)) {
            KERNEL_LOG_ERROR("arch92 sparse index and count shapes disagree.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    std::vector<int32_t> qLengths, kvLengths;
    const bool tnd = layout == "TND";
    if (!ReadLengths(ctx.Input(2), ctx.Input(4), tnd, batch, maxQ, qLengths) ||
        !ReadLengths(ctx.Input(3), ctx.Input(5), tnd, batch, maxKv, kvLengths)) {
        KERNEL_LOG_ERROR("Invalid arch92 sequence length or TND cumulative lengths.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const ScheduleInput input{static_cast<int32_t>(batch),
                              static_cast<int32_t>(kvHeads),
                              static_cast<int32_t>(blocks),
                              static_cast<int32_t>(rows),
                              static_cast<int32_t>(by),
                              static_cast<int32_t>(qHeads / kvHeads),
                              cores,
                              static_cast<const int32_t*>(counts->GetData()),
                              qLengths.data(),
                              kvLengths.data()};
    if (!WriteSchedule(input, static_cast<int32_t*>(output->GetData()), capacity)) {
        KERNEL_LOG_ERROR("Invalid arch92 MSA sparse count or sequence length.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}
} // namespace gsag_meta_arch92
} // namespace aicpu
#endif
