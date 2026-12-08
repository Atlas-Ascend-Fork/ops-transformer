/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_token_permute_grad_infershape.cpp
 * \brief
 */
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
static constexpr int64_t UNKNOWN_RANK_DIM_VALUE_ = -2;
static constexpr int64_t UNKNOWN_DIM_VALUE_ = -1;

static ge::graphStatus InferShapeForMoeTokenPermuteGrad(gert::InferShapeContext* context)
{
    const gert::Shape* permuted_inputs_shape = context->GetInputShape(0);
    const gert::Shape* sorted_indices_shape = context->GetInputShape(1);
    const int64_t* top_k = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    int64_t topk = *top_k;
    if (topk <= 0) {
        std::string topkStr = std::to_string(topk);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "num_topk", topkStr, "must be greater than 0");
        return GRAPH_FAILED;
    }

    gert::Shape* out_shape = context->GetOutputShape(0);
    if (Ops::Base::IsUnknownRank(*permuted_inputs_shape) ||
        (sorted_indices_shape != nullptr && Ops::Base::IsUnknownRank(*sorted_indices_shape))) {
        OP_LOGD(context->GetNodeName(), "Input shape is -2, set output shape to (-2)");
        out_shape->SetDimNum(1);
        out_shape->SetDim(0, UNKNOWN_RANK_DIM_VALUE_);
        return GRAPH_SUCCESS;
    }
    if (permuted_inputs_shape->GetDimNum() != 2) {
        OP_LOGW(context->GetNodeName(),
                "Parameter permuted_output_grad has rank %lu, expected 2D; inferred output shape may be invalid. "
                "Please pass a 2D permuted_output_grad tensor.",
                static_cast<unsigned long>(permuted_inputs_shape->GetDimNum()));
    }

    int64_t tokens_num = 0;
    if (sorted_indices_shape != nullptr) {
        if (sorted_indices_shape->GetDimNum() != 1) {
            OP_LOGW(context->GetNodeName(),
                    "Parameter sorted_indices has rank %lu, expected 1D; inferred output shape may be invalid. Please "
                    "pass a 1D sorted_indices tensor.",
                    static_cast<unsigned long>(sorted_indices_shape->GetDimNum()));
        }
        int64_t indices_len = (sorted_indices_shape->GetDimNum() > 0) ? sorted_indices_shape->GetDim(0) : 0;
        if (indices_len != UNKNOWN_DIM_VALUE_ && (indices_len < 0 || indices_len % topk != 0)) {
            OP_LOGW(context->GetNodeName(),
                    "Parameter sorted_indices dim 0 [%ld] is not a non-negative multiple of num_topk [%ld]; inferred "
                    "token count may be truncated. Please align sorted_indices length with a multiple of num_topk.",
                    indices_len, topk);
        }
        tokens_num = (indices_len == UNKNOWN_DIM_VALUE_) ? UNKNOWN_DIM_VALUE_ : (indices_len / topk);
    } else {
        int64_t grad_rows = (permuted_inputs_shape->GetDimNum() > 0) ? permuted_inputs_shape->GetDim(0) : 0;
        tokens_num = (grad_rows == UNKNOWN_DIM_VALUE_) ? UNKNOWN_DIM_VALUE_ : (grad_rows / topk);
    }
    int64_t hidden_size = (permuted_inputs_shape->GetDimNum() > 1) ? permuted_inputs_shape->GetDim(1) : 0;

    const int8_t out_dim_num = 2;
    out_shape->SetDimNum(out_dim_num);
    out_shape->SetDim(0, tokens_num);
    out_shape->SetDim(1, hidden_size);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMoeTokenPermuteGrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MoeTokenPermuteGrad)
    .InferShape(InferShapeForMoeTokenPermuteGrad)
    .InferDataType(InferDataTypeForMoeTokenPermuteGrad);
} // namespace ops
