/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_infershape.cpp
 * \brief MixedQuantFlashMla算子InferShape实现
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/log.h"

using namespace ge;
using Ops::Base::ToString;

namespace ops {

// Attribute indices match the order declared in mixed_quant_flash_mla_def.cpp.
static constexpr size_t ATTR_IDX_HEAD_DIM_V = 5;
static constexpr size_t ATTR_IDX_LAYOUT_Q = 6;
static constexpr size_t ATTR_IDX_LAYOUT_OUT = 8;
static constexpr size_t ATTR_IDX_RETURN_SOFTMAX_LSE = 9;

static constexpr size_t INPUT_IDX_Q = 0;

static constexpr size_t OUTPUT_IDX_ATTN_OUT = 0;
static constexpr size_t OUTPUT_IDX_SOFTMAX_LSE = 1;

static constexpr int64_t MLA_HEAD_DIM_V_DEFAULT = 512;

static std::string ToUpper(std::string s)
{
    for (auto& c : s) {
        c = static_cast<char>(toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

ge::graphStatus InferShapeMixedQuantFlashMla(gert::InferShapeContext* context)
{
    OP_LOGI(context, "MixedQuantFlashMla InferShape start.");
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* qShape = context->GetInputShape(INPUT_IDX_Q);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* layoutQ = attrs->GetAttrPointer<char>(ATTR_IDX_LAYOUT_Q);
    const char* layoutOut = attrs->GetAttrPointer<char>(ATTR_IDX_LAYOUT_OUT);
    const int64_t* headDimVPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_HEAD_DIM_V);
    const bool* returnSoftmaxLsePtr = attrs->GetAttrPointer<bool>(ATTR_IDX_RETURN_SOFTMAX_LSE);
    OP_CHECK_NULL_WITH_CONTEXT(context, layoutQ);
    OP_CHECK_NULL_WITH_CONTEXT(context, layoutOut);
    OP_CHECK_NULL_WITH_CONTEXT(context, headDimVPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, returnSoftmaxLsePtr);

    bool returnSoftmaxLse = *returnSoftmaxLsePtr;
    int64_t headDimV = *headDimVPtr;
    if (headDimV != MLA_HEAD_DIM_V_DEFAULT) {
        OP_LOGE(context, "A16C4 requires head_dim_v=512, but got %ld.", headDimV);
        return ge::GRAPH_FAILED;
    }

    std::string layoutQStr = ToUpper(std::string(layoutQ));
    std::string layoutOutStr = ToUpper(std::string(layoutOut));

    OP_LOGI(context, "MixedQuantFlashMla InferShape: layoutQ=%s, layoutOut=%s, headDimV=%ld, returnLSE=%d.",
            layoutQStr.c_str(), layoutOutStr.c_str(), headDimV, static_cast<int>(returnSoftmaxLse));

    if (layoutQStr != "TND" || layoutOutStr != "TND" || qShape->GetDimNum() != 3) {
        OP_LOGE(context, "A16C4 requires TND Q/output and a rank-3 query.");
        return ge::GRAPH_FAILED;
    }
    const int64_t seqLenQ = qShape->GetDim(0);
    const int64_t numHeadsQ = qShape->GetDim(1);

    gert::Shape* attnOutShape = context->GetOutputShape(OUTPUT_IDX_ATTN_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, attnOutShape);

    attnOutShape->SetDimNum(3);
    attnOutShape->SetDim(0, seqLenQ);
    attnOutShape->SetDim(1, numHeadsQ);
    attnOutShape->SetDim(2, headDimV);

    gert::Shape* lseShape = context->GetOutputShape(OUTPUT_IDX_SOFTMAX_LSE);
    OP_CHECK_NULL_WITH_CONTEXT(context, lseShape);
    if (returnSoftmaxLse) {
        lseShape->SetDimNum(2);
        lseShape->SetDim(0, numHeadsQ);
        lseShape->SetDim(1, seqLenQ);
    } else {
        lseShape->SetDimNum(1);
        lseShape->SetDim(0, 0);
    }

    OP_LOGI(context, "MixedQuantFlashMla InferShape done. attnOut dims=%zu.", attnOutShape->GetDimNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMixedQuantFlashMla(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::graphStatus status = context->SetOutputDataType(OUTPUT_IDX_ATTN_OUT, ge::DT_BF16);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    status = context->SetOutputDataType(OUTPUT_IDX_SOFTMAX_LSE, ge::DT_FLOAT);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MixedQuantFlashMla)
    .InferShape(InferShapeMixedQuantFlashMla)
    .InferDataType(InferDataTypeMixedQuantFlashMla);

} // namespace ops
