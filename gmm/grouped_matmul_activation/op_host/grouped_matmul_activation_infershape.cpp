/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include <string>
#include "../../grouped_matmul/op_host/grouped_matmul_host_util.h"
#include "../../grouped_matmul_swiglu_quant_v2/op_host/grouped_matmul_swiglu_quant_v2_host_utils.h"

namespace ops {
namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t ND_WEIGHT_DIM_NUM = 3;
constexpr size_t TRANSPOSED_N_DIM = 1;
constexpr size_t N_DIM = 2;
constexpr int64_t FEATURE_ALIGNMENT = 128L;
constexpr int64_t SWIGLU_SPLIT_FACTOR = 2L;

ge::graphStatus InferActivationOutputShape(gert::InferShapeContext* context, uint32_t inputIndex, size_t expectedRank,
                                           const char* inputName, uint32_t transposeAttrIndex)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetNodeName());
    const auto* xShape = context->GetInputShape(0);
    const auto* nShape = context->GetDynamicInputShape(inputIndex, 0);
    const auto* attrs = context->GetAttrs();
    auto* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, nShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_IF(xShape->GetDimNum() != MATRIX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x",
                                                         std::to_string(xShape->GetDimNum()), "must be 2D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        nShape->GetDimNum() != expectedRank,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), inputName, std::to_string(nShape->GetDimNum()),
                                                 "must be " + std::to_string(expectedRank) + "D"),
        return ge::GRAPH_FAILED);
    const auto* trans = attrs->GetBool(transposeAttrIndex);
    const int64_t n = nShape->GetDim(trans != nullptr && *trans ? TRANSPOSED_N_DIM : N_DIM);
    OP_CHECK_IF(n != -1 && (n <= 0 || n % FEATURE_ALIGNMENT != 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "N", std::to_string(n),
                                                      "must be positive and divisible by 128"),
                return ge::GRAPH_FAILED);
    yShape->SetDimNum(MATRIX_DIM_NUM);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, n == -1 ? -1 : n / SWIGLU_SPLIT_FACTOR);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape4GroupedMatmulActivation(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* xDesc = context->GetInputDesc(GroupedMatmulActivationNoQuantParams::X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    if (xDesc->GetDataType() == ge::DT_BF16 || xDesc->GetDataType() == ge::DT_FLOAT16) {
        return InferActivationOutputShape(context, GroupedMatmulActivationNoQuantParams::WEIGHT_INDEX,
                                          ND_WEIGHT_DIM_NUM, "weight",
                                          GroupedMatmulActivationNoQuantParams::ATTR_INDEX_TRANSPOSE_WEIGHT);
    }
    return InferActivationOutputShape(context, GroupedMatmulSwigluQuantParamsV2::SCALE_INDEX,
                                      GroupedMatmulSwigluQuantParamsV2::MX_WEIGHT_SCALE_DIM, "weight_scale",
                                      GroupedMatmulActivationParams::ATTR_INDEX_TRANSPOSE_WEIGHT);
}

ge::graphStatus InferDataType4GroupedMatmulActivation(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto xType = context->GetInputDataType(GroupedMatmulActivationNoQuantParams::X_INDEX);
    return context->SetOutputDataType(0, xType == ge::DT_FLOAT16 ? ge::DT_FLOAT16 : ge::DT_BF16);
}
} // namespace

IMPL_OP_INFERSHAPE(GroupedMatmulActivation)
    .InferShape(InferShape4GroupedMatmulActivation)
    .InferDataType(InferDataType4GroupedMatmulActivation);
} // namespace ops
