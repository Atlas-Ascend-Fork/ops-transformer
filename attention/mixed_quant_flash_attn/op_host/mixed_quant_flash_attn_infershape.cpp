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
 * \file mixed_quant_flash_attn_infershape.cpp
 * \brief MixedQuantFlashAttn算子InferShape实现
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/log.h"
#include "mixed_quant_flash_attn_tiling_common.h"

using namespace ge;

namespace ops {

using namespace optiling::mixed_quant_flash_attn;

static constexpr size_t ATTR_IDX_QUANT_MODE = 0;
static constexpr size_t ATTR_IDX_SOFTMAX_SCALE = 1;
static constexpr size_t ATTR_IDX_MASK_MODE = 2;
static constexpr size_t ATTR_IDX_WIN_LEFT = 3;
static constexpr size_t ATTR_IDX_WIN_RIGHT = 4;
static constexpr size_t ATTR_IDX_MAX_SEQLEN_Q = 5;
static constexpr size_t ATTR_IDX_MAX_SEQLEN_KV = 6;
static constexpr size_t ATTR_IDX_LAYOUT_Q = 7;
static constexpr size_t ATTR_IDX_LAYOUT_KV = 8;
static constexpr size_t ATTR_IDX_LAYOUT_OUT = 9;
static constexpr size_t ATTR_IDX_RETURN_SOFTMAX_LSE = 10;

static constexpr size_t INPUT_IDX_Q = 0;
static constexpr size_t INPUT_IDX_K = 1;
static constexpr size_t INPUT_IDX_V = 2;
static constexpr size_t INPUT_IDX_K_DESCALE = 3;
static constexpr size_t INPUT_IDX_V_DESCALE = 4;
// Output Index
static constexpr size_t OUTPUT_IDX_ATTN_OUT = 0;
static constexpr size_t OUTPUT_IDX_SOFTMAX_LSE = 1;

static constexpr int FA_SOFTMAX_LSE_LAST_DIM = 1;

ge::graphStatus InferShapeMixedQuantFlashAttn(gert::InferShapeContext* context)
{
    OP_LOGI(context, "MixedQuantFlashAttn InferShape start.");
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* qShape = context->GetInputShape(INPUT_IDX_Q);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    const gert::Shape* kShape = context->GetInputShape(INPUT_IDX_K);
    OP_CHECK_NULL_WITH_CONTEXT(context, kShape);
    const gert::Shape* vShape = context->GetInputShape(INPUT_IDX_V);
    OP_CHECK_NULL_WITH_CONTEXT(context, vShape);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* layoutQ = attrs->GetAttrPointer<char>(ATTR_IDX_LAYOUT_Q);
    const char* layoutKv = attrs->GetAttrPointer<char>(ATTR_IDX_LAYOUT_KV);
    const char* layoutOut = attrs->GetAttrPointer<char>(ATTR_IDX_LAYOUT_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, layoutQ);
    OP_CHECK_NULL_WITH_CONTEXT(context, layoutKv);
    OP_CHECK_NULL_WITH_CONTEXT(context, layoutOut);

    auto returnSoftmaxLsePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_RETURN_SOFTMAX_LSE);
    OP_CHECK_NULL_WITH_CONTEXT(context, returnSoftmaxLsePtr);
    int64_t returnSoftmaxLse = *returnSoftmaxLsePtr;

    std::string layoutQStr = std::string(layoutQ);
    std::string layoutKvStr = std::string(layoutKv);
    std::string layoutOutStr = std::string(layoutOut);

    for (auto& c : layoutQStr) {
        c = static_cast<char>(toupper(static_cast<unsigned char>(c)));
    }
    for (auto& c : layoutKvStr) {
        c = static_cast<char>(toupper(static_cast<unsigned char>(c)));
    }
    for (auto& c : layoutOutStr) {
        c = static_cast<char>(toupper(static_cast<unsigned char>(c)));
    }

    OP_LOGI(context, "MixedQuantFlashAttn InferShape: layoutQ=%s, layoutKv=%s, layoutOut=%s, returnLSE=%ld.",
            layoutQStr.c_str(), layoutKvStr.c_str(), layoutOutStr.c_str(), returnSoftmaxLse);

    int64_t batchSize = 1;
    int64_t numHeadsQ = 0;
    int64_t seqLenQ = 0;
    int64_t headDim = 0;
    bool isTND = false;

    if (layoutQStr == "BSND") {
        if (qShape->GetDimNum() != DIM_NUM_4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "q",
                                                     std::to_string(qShape->GetDimNum()).c_str(),
                                                     "When layout_q is BSND, the shape dim of q must be 4");
            return ge::GRAPH_FAILED;
        }
        batchSize = qShape->GetDim(DIM_0);
        seqLenQ = qShape->GetDim(DIM_1);
        numHeadsQ = qShape->GetDim(DIM_2);
        headDim = qShape->GetDim(DIM_3);
    } else if (layoutQStr == "BNSD") {
        if (qShape->GetDimNum() != DIM_NUM_4) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "q",
                                                     std::to_string(qShape->GetDimNum()).c_str(),
                                                     "When layout_q is BNSD, the shape dim of q must be 4");
            return ge::GRAPH_FAILED;
        }
        batchSize = qShape->GetDim(DIM_0);
        numHeadsQ = qShape->GetDim(DIM_1);
        seqLenQ = qShape->GetDim(DIM_2);
        headDim = qShape->GetDim(DIM_3);
    } else if (layoutQStr == "TND") {
        if (qShape->GetDimNum() != DIM_NUM_3) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "q",
                                                     std::to_string(qShape->GetDimNum()).c_str(),
                                                     "When layout_q is TND, the shape dim of q must be 3");
            return ge::GRAPH_FAILED;
        }
        seqLenQ = qShape->GetDim(DIM_0);
        numHeadsQ = qShape->GetDim(DIM_1);
        headDim = qShape->GetDim(DIM_2);
        isTND = true;
    } else {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "layout_q", layoutQStr.c_str(), "BSND, BNSD or TND");
        return ge::GRAPH_FAILED;
    }

    int64_t headDimV = headDim;
    if (layoutKvStr == "PA_BBND" && vShape->GetDimNum() >= DIM_NUM_4) {
        headDimV = vShape->GetDim(DIM_3);
    } else if (layoutKvStr == "PA_BNBD" && vShape->GetDimNum() >= DIM_NUM_4) {
        headDimV = vShape->GetDim(DIM_3);
    }

    gert::Shape* attnOutShape = context->GetOutputShape(OUTPUT_IDX_ATTN_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, attnOutShape);

    if (layoutOutStr == "BSND") {
        attnOutShape->SetDimNum(DIM_NUM_4);
        attnOutShape->SetDim(DIM_0, batchSize);
        attnOutShape->SetDim(DIM_1, seqLenQ);
        attnOutShape->SetDim(DIM_2, numHeadsQ);
        attnOutShape->SetDim(DIM_3, headDimV);
    } else if (layoutOutStr == "BNSD") {
        attnOutShape->SetDimNum(DIM_NUM_4);
        attnOutShape->SetDim(DIM_0, batchSize);
        attnOutShape->SetDim(DIM_1, numHeadsQ);
        attnOutShape->SetDim(DIM_2, seqLenQ);
        attnOutShape->SetDim(DIM_3, headDimV);
    } else if (layoutOutStr == "TND") {
        attnOutShape->SetDimNum(DIM_NUM_3);
        attnOutShape->SetDim(DIM_0, seqLenQ);
        attnOutShape->SetDim(DIM_1, numHeadsQ);
        attnOutShape->SetDim(DIM_2, headDimV);
    } else {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "layout_attn_out", layoutOutStr.c_str(), "BSND, BNSD or TND");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* lseShape = context->GetOutputShape(OUTPUT_IDX_SOFTMAX_LSE);
    if (lseShape != nullptr) {
        if (returnSoftmaxLse != 0) {
            if (isTND) {
                lseShape->SetDimNum(DIM_NUM_2);
                lseShape->SetDim(DIM_0, seqLenQ);
                lseShape->SetDim(DIM_1, numHeadsQ);
            } else {
                lseShape->SetDimNum(DIM_NUM_3);
                lseShape->SetDim(DIM_0, batchSize);
                lseShape->SetDim(DIM_1, numHeadsQ);
                lseShape->SetDim(DIM_2, seqLenQ);
            }
        } else {
            lseShape->SetDimNum(DIM_NUM_1);
            lseShape->SetDim(DIM_0, 0);
        }
    }

    OP_LOGI(context, "MixedQuantFlashAttn InferShape done. attnOut dims=%zu.", attnOutShape->GetDimNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMixedQuantFlashAttn(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto qDtype = context->GetInputDataType(INPUT_IDX_Q);
    context->SetOutputDataType(OUTPUT_IDX_ATTN_OUT, qDtype);
    context->SetOutputDataType(OUTPUT_IDX_SOFTMAX_LSE, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MixedQuantFlashAttn)
    .InferShape(InferShapeMixedQuantFlashAttn)
    .InferDataType(InferDataTypeMixedQuantFlashAttn);

} // namespace ops
