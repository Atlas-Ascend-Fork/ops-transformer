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
 * \file moe_token_permute_with_routing_map_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeForMoeTokenPermuteWithRoutingMapGrad(gert::InferShapeContext* context)
{
    const gert::Shape* permuted_token_output_grad_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, permuted_token_output_grad_shape);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* tokens_num = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tokens_num);
    int64_t tokensNum = *tokens_num;
    OP_CHECK_IF(tokensNum <= 0,
                OP_LOGE(context->GetNodeName(), "tokens_num should be larger than 0, but got %ld.", tokensNum),
                return GRAPH_FAILED);

    int64_t hidden_size = permuted_token_output_grad_shape->GetDim(1);
    int64_t topk_num = permuted_token_output_grad_shape->GetDim(0) / tokensNum;

    gert::Shape* tokens_grad_out_shape = context->GetOutputShape(0);
    gert::Shape* probs_grad_out_optional_shape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tokens_grad_out_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, probs_grad_out_optional_shape);
    const int64_t out_dim_num = 2;
    tokens_grad_out_shape->SetDimNum(out_dim_num);
    tokens_grad_out_shape->SetDim(0, tokensNum);
    tokens_grad_out_shape->SetDim(1, hidden_size);
    probs_grad_out_optional_shape->SetDimNum(out_dim_num);
    probs_grad_out_optional_shape->SetDim(0, tokensNum);
    probs_grad_out_optional_shape->SetDim(1, topk_num);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMoeTokenPermuteWithRoutingMapGrad(gert::InferDataTypeContext* context)
{
    const ge::DataType token_grad_dtype = context->GetInputDataType(0);
    const ge::DataType probs_grad_dtype = context->GetInputDataType(1);
    context->SetOutputDataType(0, token_grad_dtype);
    context->SetOutputDataType(1, probs_grad_dtype == ge::DT_UNDEFINED ? token_grad_dtype : probs_grad_dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MoeTokenPermuteWithRoutingMapGrad)
    .InferShape(InferShapeForMoeTokenPermuteWithRoutingMapGrad)
    .InferDataType(InferDataTypeForMoeTokenPermuteWithRoutingMapGrad);
} // namespace ops
