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
 * \file kv_quant_sparse_flash_attention_v2_infershape.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include <vector>
#include "err/ops_err.h"

using namespace ge;

namespace ops {
// Inputs Index
constexpr size_t QSFA_QUERY_INPUT_INDEX = 0;
constexpr size_t KEY_INPUT_INDEX = 1;
// Attributes Index
constexpr uint32_t QSFA_LAYOUT_QUERY_ATTR_INDEX = 4;
constexpr uint32_t LAYOUT_KV_ATTR_INDEX = 5;
constexpr uint32_t QSFA_ROPE_HEAD_DIM_ATTR_INDEX = 12;
constexpr uint32_t RETURN_SOFTMAX_LSE_ATTR_INDEX = 13;
// Dim Index
constexpr uint32_t QSFA_DIM_INDEX_0 = 0;
constexpr uint32_t QSFA_DIM_INDEX_1 = 1;
constexpr uint32_t QSFA_DIM_INDEX_2 = 2;
constexpr uint32_t QSFA_DIM_INDEX_3 = 3;
constexpr uint32_t QSFA_DIM_NUM_3 = 3;
constexpr uint32_t QSFA_DIM_NUM_4 = 4;
constexpr uint32_t DIM_NUM_1 = 1;

namespace {
void ReportInferShapeFailure(const char* opName, const char* reason)
{
    opName = opName == nullptr ? "KvQuantSparseFlashAttentionV2" : opName;
    OP_LOGE_WITHOUT_REPORT(opName, "%s.", reason);
    REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName, reason}));
}
} // namespace

// 设置attention_out的shape: query shape去掉rope_head_dim维度
inline void SetQSFAAttentionOutShape(const gert::Shape* queryShape, gert::Shape* attentionOutShape,
                                     const std::string& inputLayoutQueryPtrStr, const int64_t ropeHeadDim)
{
    *attentionOutShape = *queryShape;
    if (inputLayoutQueryPtrStr == "BSND") {
        attentionOutShape->SetDimNum(QSFA_DIM_NUM_4);
        attentionOutShape->SetDim(QSFA_DIM_INDEX_0, queryShape->GetDim(QSFA_DIM_INDEX_0));
        attentionOutShape->SetDim(QSFA_DIM_INDEX_1, queryShape->GetDim(QSFA_DIM_INDEX_1));
        attentionOutShape->SetDim(QSFA_DIM_INDEX_2, queryShape->GetDim(QSFA_DIM_INDEX_2));
        if (queryShape->GetDim(QSFA_DIM_INDEX_3) != -1) {
            attentionOutShape->SetDim(QSFA_DIM_INDEX_3, queryShape->GetDim(QSFA_DIM_INDEX_3) - ropeHeadDim);
        }
    } else { // TND
        attentionOutShape->SetDimNum(QSFA_DIM_NUM_3);
        attentionOutShape->SetDim(QSFA_DIM_INDEX_0, queryShape->GetDim(QSFA_DIM_INDEX_0));
        attentionOutShape->SetDim(QSFA_DIM_INDEX_1, queryShape->GetDim(QSFA_DIM_INDEX_1));
        if (queryShape->GetDim(QSFA_DIM_INDEX_2) != -1) {
            attentionOutShape->SetDim(QSFA_DIM_INDEX_2, queryShape->GetDim(QSFA_DIM_INDEX_2) - ropeHeadDim);
        }
    }
}

ge::graphStatus InferShapeKvQuantSparseFlashAttentionV2(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr,
                ReportInferShapeFailure("KvQuantSparseFlashAttentionV2", "InferShape context is null"),
                return ge::GRAPH_FAILED);
    const gert::Shape* queryShape = context->GetInputShape(QSFA_QUERY_INPUT_INDEX);
    OP_CHECK_IF(queryShape == nullptr, ReportInferShapeFailure(context->GetNodeName(), "The query shape is missing"),
                return ge::GRAPH_FAILED);
    const gert::Shape* keyShape = context->GetInputShape(KEY_INPUT_INDEX);
    OP_CHECK_IF(keyShape == nullptr, ReportInferShapeFailure(context->GetNodeName(), "The key shape is missing"),
                return ge::GRAPH_FAILED);
    gert::Shape* attentionOutShape = context->GetOutputShape(0);
    OP_CHECK_IF(attentionOutShape == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The attention_out shape is missing"),
                return ge::GRAPH_FAILED);
    gert::Shape* softmaxMaxShape = context->GetOutputShape(1);
    OP_CHECK_IF(softmaxMaxShape == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The softmax_max shape is missing"),
                return ge::GRAPH_FAILED);
    gert::Shape* softmaxSumShape = context->GetOutputShape(2);
    OP_CHECK_IF(softmaxSumShape == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The softmax_sum shape is missing"),
                return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        ReportInferShapeFailure(context->GetNodeName(), "The InferShape context is missing the attribute container"),
        return ge::GRAPH_FAILED);
    const char* inputLayoutQueryPtr = attrs->GetAttrPointer<char>(QSFA_LAYOUT_QUERY_ATTR_INDEX);
    OP_CHECK_IF(inputLayoutQueryPtr == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The layout_query attribute is missing"),
                return ge::GRAPH_FAILED);
    std::string inputLayoutQueryPtrStr = std::string(inputLayoutQueryPtr);
    const char* inputLayoutKvPtr = attrs->GetAttrPointer<char>(LAYOUT_KV_ATTR_INDEX);
    OP_CHECK_IF(inputLayoutKvPtr == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The layout_kv attribute is missing"),
                return ge::GRAPH_FAILED);
    std::string inputLayoutKvPtrStr = std::string(inputLayoutKvPtr);
    const int64_t* ropeHeadDimPtr = attrs->GetAttrPointer<int64_t>(QSFA_ROPE_HEAD_DIM_ATTR_INDEX);
    OP_CHECK_IF(ropeHeadDimPtr == nullptr,
                ReportInferShapeFailure(context->GetNodeName(), "The rope_head_dim attribute is missing"),
                return ge::GRAPH_FAILED);
    const int64_t ropeHeadDim = *ropeHeadDimPtr;
    const bool* returnSoftmaxLsePtr = attrs->GetAttrPointer<bool>(RETURN_SOFTMAX_LSE_ATTR_INDEX);
    bool returnSoftmaxLse = (returnSoftmaxLsePtr != nullptr) ? *returnSoftmaxLsePtr : false;

    SetQSFAAttentionOutShape(queryShape, attentionOutShape, inputLayoutQueryPtrStr, ropeHeadDim);

    if (returnSoftmaxLse) {
        int64_t kvHeadNum = 0;
        if (inputLayoutKvPtrStr == "TND") {
            kvHeadNum = keyShape->GetDim(QSFA_DIM_INDEX_1);
        } else {
            kvHeadNum = keyShape->GetDim(QSFA_DIM_INDEX_2);
        }
        OP_CHECK_IF(kvHeadNum == 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "key", Ops::Base::ToString(*keyShape),
                        "The number of KV heads must not be 0 when return_softmax_lse is true"),
                    return ge::GRAPH_FAILED);
        int64_t queryHeadNum = (inputLayoutQueryPtrStr == "BSND") ? queryShape->GetDim(QSFA_DIM_INDEX_2) :
                                                                    queryShape->GetDim(QSFA_DIM_INDEX_1);
        // 动态shape(-1)场景g保持-1, 正常场景整除计算group数
        int64_t g = -1;
        if (kvHeadNum > 0 && queryHeadNum != -1) {
            g = queryHeadNum / kvHeadNum;
        }
        if (inputLayoutQueryPtrStr == "BSND") {
            softmaxMaxShape->SetDimNum(QSFA_DIM_NUM_4);
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_0, queryShape->GetDim(QSFA_DIM_INDEX_0));
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_1, kvHeadNum);
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_2, queryShape->GetDim(QSFA_DIM_INDEX_1));
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_3, g);

            softmaxSumShape->SetDimNum(QSFA_DIM_NUM_4);
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_0, queryShape->GetDim(QSFA_DIM_INDEX_0));
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_1, kvHeadNum);
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_2, queryShape->GetDim(QSFA_DIM_INDEX_1));
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_3, g);
        } else {
            softmaxMaxShape->SetDimNum(QSFA_DIM_NUM_3);
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_0, kvHeadNum);
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_1, queryShape->GetDim(QSFA_DIM_INDEX_0));
            softmaxMaxShape->SetDim(QSFA_DIM_INDEX_2, g);

            softmaxSumShape->SetDimNum(QSFA_DIM_NUM_3);
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_0, kvHeadNum);
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_1, queryShape->GetDim(QSFA_DIM_INDEX_0));
            softmaxSumShape->SetDim(QSFA_DIM_INDEX_2, g);
        }
    } else {
        softmaxMaxShape->SetDimNum(DIM_NUM_1);
        softmaxMaxShape->SetDim(QSFA_DIM_INDEX_0, 0);
        softmaxSumShape->SetDimNum(DIM_NUM_1);
        softmaxSumShape->SetDim(QSFA_DIM_INDEX_0, 0);
    }
    return GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeKvQuantSparseFlashAttentionV2(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr,
                ReportInferShapeFailure("KvQuantSparseFlashAttentionV2", "InferDataType context is null"),
                return ge::GRAPH_FAILED);
    const auto inputDataType = context->GetInputDataType(QSFA_QUERY_INPUT_INDEX);
    context->SetOutputDataType(0, inputDataType);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT); // 2：设置输出数据类型，第三个输出为浮点型
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KvQuantSparseFlashAttentionV2)
    .InferShape(InferShapeKvQuantSparseFlashAttentionV2)
    .InferDataType(InferDataTypeKvQuantSparseFlashAttentionV2);
} // namespace ops
