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
 * \file sparse_flash_attention_proto.cpp
 * \brief
 */

#include "log/log.h"
#include <string>
#include <vector>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "err/ops_err.h"

using namespace ge;

namespace ops {
constexpr size_t QUERY_INPUT_INDEX = 0;
constexpr size_t KEY_INPUT_INDEX = 1;

constexpr uint32_t DIM_NUM_1 = 1;
constexpr uint32_t DIM_NUM_3 = 3;
constexpr uint32_t DIM_NUM_4 = 4;
constexpr uint32_t DIM_INDEX_0 = 0;
constexpr uint32_t DIM_INDEX_1 = 1;
constexpr uint32_t DIM_INDEX_2 = 2;
constexpr uint32_t DIM_INDEX_3 = 3;
constexpr uint32_t LAYOUT_KEY_ATTR_INDEX = 3;
constexpr uint32_t RETURN_SOFTMAX_LSE_INDEX = 8;
constexpr uint32_t ATTENTION_OUT_DTYPE_INDEX = 9;

constexpr uint32_t OUTPUT_INDEX_0 = 0;
constexpr uint32_t OUTPUT_INDEX_1 = 1;
constexpr uint32_t OUTPUT_INDEX_2 = 2;

static std::vector<int64_t> ToVectorFunc(const gert::Shape* shape)
{
    size_t shapeSize = shape->GetDimNum();
    std::vector<int64_t> shapeVec(shapeSize, 0);

    for (size_t i = 0; i < shapeSize; i++) {
        shapeVec[i] = shape->GetDim(i);
    }
    return shapeVec;
}

static std::string ToStringFunc(const gert::Shape* shape)
{
    std::ostringstream oss;
    auto v = ToVectorFunc(shape);
    if (v.size() > 0) {
        for (size_t i = 0; i < v.size() - 1; ++i) {
            oss << v[i] << ", ";
        }
        oss << v[v.size() - 1];
    }
    return oss.str();
}

static int64_t GetKvHeadNum(const gert::Shape* kvShape, const std::string& layoutKv)
{
    if (layoutKv == "TND") {
        return kvShape->GetDim(DIM_INDEX_1);
    }
    return kvShape->GetDim(DIM_INDEX_2);
}

ge::graphStatus InferShapeSparseFlashAttention(gert::InferShapeContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SparseFlashAttention", "context", "InferShapeContext is nullptr"),
        return ge::GRAPH_FAILED);
    const gert::Shape* queryShape = context->GetInputShape(QUERY_INPUT_INDEX);
    OP_CHECK_IF(queryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "query"),
                return ge::GRAPH_FAILED);

    const gert::Shape* keyShape = context->GetInputShape(KEY_INPUT_INDEX);
    OP_CHECK_IF(keyShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "key"),
                return ge::GRAPH_FAILED);

    gert::Shape* attentionOutShape = context->GetOutputShape(0);
    OP_CHECK_IF(
        attentionOutShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "attentionOutShape",
            "Required attentionOutShape metadata is null; context->GetOutputShape(0) must provide a valid object."),
        return ge::GRAPH_FAILED);
    *attentionOutShape = *queryShape;

    gert::Shape* softmaxMaxShape = context->GetOutputShape(1);
    OP_CHECK_IF(
        softmaxMaxShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "softmaxMaxShape",
            "Required softmaxMaxShape metadata is null; context->GetOutputShape(1) must provide a valid object."),
        return ge::GRAPH_FAILED);

    gert::Shape* softmaxSumShape = context->GetOutputShape(2);
    OP_CHECK_IF(
        softmaxSumShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "softmaxSumShape",
            "Required softmaxSumShape metadata is null; context->GetOutputShape(2) must provide a valid object."),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "attrs",
                    "Required attrs metadata is null; context->GetAttrs() must provide a valid object."),
                return ge::GRAPH_FAILED);
    const char* inputLayoutKeyPtr = attrs->GetAttrPointer<char>(LAYOUT_KEY_ATTR_INDEX);
    OP_CHECK_IF(inputLayoutKeyPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "layout_kv"),
                return ge::GRAPH_FAILED);
    std::string inputLayoutKeyPtrStr = std::string(inputLayoutKeyPtr);
    const bool* lse_flag = attrs->GetAttrPointer<bool>(RETURN_SOFTMAX_LSE_INDEX);
    OP_CHECK_IF(lse_flag == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "return_softmax_lse"),
                return ge::GRAPH_FAILED);
    bool return_softmax_lse = (lse_flag != nullptr) ? *lse_flag : false;

    int64_t kvHeadNum = GetKvHeadNum(keyShape, inputLayoutKeyPtrStr);
    OP_CHECK_IF(kvHeadNum == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("SparseFlashAttention", "key", ToStringFunc(keyShape).c_str(),
                                                      "The head num of key should not be 0"),
                return ge::GRAPH_FAILED);

    if (return_softmax_lse) {
        if (queryShape->GetDimNum() == DIM_NUM_3) {
            softmaxMaxShape->SetDimNum(DIM_NUM_3);
            softmaxMaxShape->SetDim(DIM_INDEX_0, kvHeadNum);
            softmaxMaxShape->SetDim(DIM_INDEX_1, queryShape->GetDim(DIM_INDEX_0));
            softmaxMaxShape->SetDim(DIM_INDEX_2, queryShape->GetDim(DIM_INDEX_1) / kvHeadNum);

            softmaxSumShape->SetDimNum(DIM_NUM_3);
            softmaxSumShape->SetDim(DIM_INDEX_0, kvHeadNum);
            softmaxSumShape->SetDim(DIM_INDEX_1, queryShape->GetDim(DIM_INDEX_0));
            softmaxSumShape->SetDim(DIM_INDEX_2, queryShape->GetDim(DIM_INDEX_1) / kvHeadNum);
        } else {
            softmaxMaxShape->SetDimNum(DIM_NUM_4);
            softmaxMaxShape->SetDim(DIM_INDEX_0, queryShape->GetDim(DIM_INDEX_0));
            softmaxMaxShape->SetDim(DIM_INDEX_1, kvHeadNum);
            softmaxMaxShape->SetDim(DIM_INDEX_2, queryShape->GetDim(DIM_INDEX_1));
            softmaxMaxShape->SetDim(DIM_INDEX_3, queryShape->GetDim(DIM_INDEX_2) / kvHeadNum);

            softmaxSumShape->SetDimNum(DIM_NUM_4);
            softmaxSumShape->SetDim(DIM_INDEX_0, queryShape->GetDim(DIM_INDEX_0));
            softmaxSumShape->SetDim(DIM_INDEX_1, kvHeadNum);
            softmaxSumShape->SetDim(DIM_INDEX_2, queryShape->GetDim(DIM_INDEX_1));
            softmaxSumShape->SetDim(DIM_INDEX_3, queryShape->GetDim(DIM_INDEX_2) / kvHeadNum);
        }
    } else {
        softmaxMaxShape->SetDimNum(DIM_NUM_1);
        softmaxMaxShape->SetDim(DIM_INDEX_0, 0);
        softmaxSumShape->SetDimNum(DIM_NUM_1);
        softmaxSumShape->SetDim(DIM_INDEX_0, 0);
    }

    return GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeSparseFlashAttention(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("SparseFlashAttention", "context", "InferShapeContext is nullptr"),
        return ge::GRAPH_FAILED);
    const auto inputDataType = context->GetInputDataType(QUERY_INPUT_INDEX);
    const auto* attrs = context->GetAttrs();
    const int64_t* outputDtype = (attrs != nullptr && attrs->GetAttrNum() > ATTENTION_OUT_DTYPE_INDEX) ?
                                     attrs->GetAttrPointer<int64_t>(ATTENTION_OUT_DTYPE_INDEX) :
                                     nullptr;
    ge::DataType resultType = inputDataType;
    if (outputDtype != nullptr && *outputDtype != static_cast<int64_t>(ge::DT_UNDEFINED)) {
        OP_CHECK_IF(
            *outputDtype != static_cast<int64_t>(ge::DT_FLOAT) && *outputDtype != static_cast<int64_t>(inputDataType),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("SparseFlashAttention", "attention_out_dtype",
                                                  std::to_string(*outputDtype),
                                                  "expected query dtype " + std::to_string(inputDataType) +
                                                      " or FP32 dtype " + std::to_string(ge::DT_FLOAT)),
            return ge::GRAPH_FAILED);
        resultType = static_cast<ge::DataType>(*outputDtype);
    }
    context->SetOutputDataType(OUTPUT_INDEX_0, resultType);
    context->SetOutputDataType(OUTPUT_INDEX_1, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_INDEX_2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SparseFlashAttention)
    .InferShape(InferShapeSparseFlashAttention)
    .InferDataType(InferDataTypeSparseFlashAttention);
} // namespace ops
