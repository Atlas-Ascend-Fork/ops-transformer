/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fag_input_checker.h"

#include "log/log.h"

namespace optiling {

bool IsOptionalTensorExist(gert::TilingContext* context, size_t index)
{
    auto shape = context->GetOptionalInputShape(index);
    return (shape != nullptr) && (shape->GetStorageShape().GetDimNum() > 0);
}

ge::graphStatus FagInputExistenceChecker::Check(FagCheckCtx& ctx)
{
    gert::TilingContext* context = ctx.context;
    OP_CHECK_IF(context->GetInputShape(Q_INDEX) == nullptr || context->GetInputShape(K_INDEX) == nullptr ||
                    context->GetInputShape(V_INDEX) == nullptr || context->GetInputShape(DOUT_INDEX) == nullptr ||
                    context->GetInputShape(ATTN_OUT_INDEX) == nullptr ||
                    context->GetInputShape(SOFTMAX_LSE_INDEX) == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(ctx.opName, "one of the required inputs (q/k/v/dout/attn_out/softmax_lse)"),
                return ge::GRAPH_PARAM_INVALID);
    for (const auto index : {SEED_TENSOR_INDEX, OFFSET_TENSOR_INDEX}) {
        const auto* shape = context->GetOptionalInputShape(index);
        if (shape == nullptr) {
            continue;
        }
        const auto* desc = context->GetOptionalInputDesc(index);
        OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_UINT64 ||
                        shape->GetStorageShape().GetDimNum() != 1 || shape->GetStorageShape().GetDim(0) != 1,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ctx.opName, index == SEED_TENSOR_INDEX ? "seed" : "offset",
                                                             "Provide a uint64 tensor with shape [1]."),
                    return ge::GRAPH_PARAM_INVALID);
    }
    const auto metadataShape = context->GetOptionalInputShape(METADATA_INDEX);
    const auto metadataDesc = context->GetOptionalInputDesc(METADATA_INDEX);
    // Every runner consumes the 16-word header and 416-word FAG body.
    // TND requires independent schedule extensions, checked after shape parsing.
    OP_CHECK_IF(metadataShape == nullptr || metadataDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(ctx.opName, "metadata"),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(metadataShape->GetStorageShape().GetDimNum() != 1 ||
                    metadataShape->GetStorageShape().GetShapeSize() < 432 ||
                    metadataDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    ctx.opName, "metadata",
                    "Expected a one-dimensional int32 tensor with at least 432 words. Got " +
                        Ops::Base::ToString(metadataDesc->GetDataType()) + " " +
                        Ops::Base::ToString(metadataShape->GetStorageShape())),
                return ge::GRAPH_PARAM_INVALID);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FagDtypeChecker::Check(FagCheckCtx& ctx)
{
    gert::TilingContext* context = ctx.context;
    const char* opName = ctx.opName;

    struct DescRef {
        const char* name;
        const gert::CompileTimeTensorDesc* desc;
    };

    auto qDesc = context->GetInputDesc(Q_INDEX);
    const DescRef others[] = {
        {"k", context->GetInputDesc(K_INDEX)},        {"v", context->GetInputDesc(V_INDEX)},
        {"dout", context->GetInputDesc(DOUT_INDEX)},  {"attn_out", context->GetInputDesc(ATTN_OUT_INDEX)},
        {"dq", context->GetOutputDesc(DQ_OUT_INDEX)}, {"dk", context->GetOutputDesc(DK_OUT_INDEX)},
        {"dv", context->GetOutputDesc(DV_OUT_INDEX)},
    };

    OP_CHECK_IF(qDesc == nullptr, OP_LOGE(opName, "failed to get input/output desc for dtype check."),
                return ge::GRAPH_PARAM_INVALID);
    for (const auto& item : others) {
        OP_CHECK_IF(item.desc == nullptr, OP_LOGE(opName, "failed to get input/output desc for dtype check."),
                    return ge::GRAPH_PARAM_INVALID);
    }

    const ge::DataType qDtype = qDesc->GetDataType();
    for (const auto& item : others) {
        OP_CHECK_IF(item.desc->GetDataType() != qDtype,
                    OP_LOGE_FOR_INVALID_DTYPE(opName, item.name, Ops::Base::ToString(item.desc->GetDataType()),
                                              Ops::Base::ToString(qDtype)),
                    return ge::GRAPH_PARAM_INVALID);
    }
    const struct {
        const char* name;
        size_t index;
    } sequenceInputs[] = {{"cu_seqlens_q", CU_SEQLENS_Q_INDEX},
                          {"cu_seqlens_kv", CU_SEQLENS_KV_INDEX},
                          {"seqused_q", SEQUSED_Q_INDEX},
                          {"seqused_kv", SEQUSED_KV_INDEX}};
    for (const auto& item : sequenceInputs) {
        // A scalar is a provided (invalid) sequence input, not an omitted one.
        if (context->GetOptionalInputShape(item.index) == nullptr) {
            continue;
        }
        const auto desc = context->GetOptionalInputDesc(item.index);
        OP_CHECK_IF(
            desc == nullptr || desc->GetDataType() != ge::DT_INT32,
            OP_LOGE_FOR_INVALID_DTYPE(opName, item.name,
                                      desc == nullptr ? "null" : Ops::Base::ToString(desc->GetDataType()), "int32"),
            return ge::GRAPH_PARAM_INVALID);
    }
    const auto sinksDesc = context->GetOptionalInputDesc(SINKS_INDEX);
    if (sinksDesc != nullptr) {
        OP_CHECK_IF(
            sinksDesc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE(opName, "sinks", Ops::Base::ToString(sinksDesc->GetDataType()), "float32"),
            return ge::GRAPH_PARAM_INVALID);
    }
    const auto dsinkDesc = context->GetOutputDesc(DSINK_OUT_INDEX);
    if (dsinkDesc != nullptr) {
        OP_CHECK_IF(
            dsinkDesc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE(opName, "dsink", Ops::Base::ToString(dsinkDesc->GetDataType()), "float32"),
            return ge::GRAPH_PARAM_INVALID);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
