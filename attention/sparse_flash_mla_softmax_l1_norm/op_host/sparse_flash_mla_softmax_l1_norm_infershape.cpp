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
 * \file sparse_flash_mla_softmax_l1_norm_infershape.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "err/ops_err.h"
#include "log/log.h"

using namespace ge;

namespace ops {
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t SPARSE_INDICES_INDEX = 3;
constexpr uint32_t SOFTMAX_L1_NORM_INDEX = 0;
constexpr uint32_t ATTR_MAX_SEQLEN_K_INDEX = 1;
constexpr uint32_t ATTR_LAYOUT_Q_INDEX = 4;

static ge::graphStatus InferShapeSparseFlashMlaSoftmaxL1Norm(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1014", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{"SparseFlashMlaSoftmaxL1Norm", "InferShape context is null."})),
                return ge::GRAPH_FAILED);
    const char* opName = context->GetNodeName() ? context->GetNodeName() : "SparseFlashMlaSoftmaxL1Norm";
    OP_LOGD(context->GetNodeName(), "Enter SparseFlashMlaSoftmaxL1Norm InferShape impl.");
    const gert::Shape* queryShape = context->GetInputShape(QUERY_INDEX);
    OP_CHECK_IF(queryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query"), return ge::GRAPH_FAILED);
    const gert::Shape* keyShape = context->GetInputShape(KEY_INDEX);
    OP_CHECK_IF(keyShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key"), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                                          (std::vector<const char*>{opName, "InferShape attributes are missing."})),
                return ge::GRAPH_FAILED);
    const char* layoutQPtr = attrs->GetAttrPointer<char>(ATTR_LAYOUT_Q_INDEX);
    OP_CHECK_IF(layoutQPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "layout_q"), return ge::GRAPH_FAILED);
    std::string layoutQStr(layoutQPtr);
    if (layoutQStr != "BSND" && layoutQStr != "TND") {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(opName, "layout_q", layoutQStr, "Expected BSND or TND");
        return ge::GRAPH_FAILED;
    }
    const int64_t* maxSeqlenKPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_SEQLEN_K_INDEX);
    int64_t maxSeqlenK = (maxSeqlenKPtr != nullptr) ? *maxSeqlenKPtr : 0;

    gert::Shape* outShape = context->GetOutputShape(SOFTMAX_L1_NORM_INDEX);
    OP_CHECK_IF(
        outShape == nullptr,
        REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{opName, "The softmax_l1_norm output shape is missing."})),
        return ge::GRAPH_FAILED);

    const gert::Shape* sparseIndiceShape = context->GetOptionalInputShape(static_cast<size_t>(SPARSE_INDICES_INDEX));
    const size_t expectedRank = layoutQStr == "BSND" ? 4 : 3;
    if (queryShape->GetDimNum() != expectedRank || keyShape->GetDimNum() != expectedRank) {
        const bool invalidQuery = queryShape->GetDimNum() != expectedRank;
        const char* name = invalidQuery ? "query" : "key";
        const size_t rank = (invalidQuery ? queryShape : keyShape)->GetDimNum();
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName, name, std::to_string(rank),
            "Expected rank " + std::to_string(expectedRank) + " for " + layoutQStr + " layout");
        return ge::GRAPH_FAILED;
    }
    if (sparseIndiceShape != nullptr && sparseIndiceShape->GetShapeSize() != 0 &&
        sparseIndiceShape->GetDimNum() != expectedRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName, "sparseIndices", std::to_string(sparseIndiceShape->GetDimNum()),
            "Expected rank " + std::to_string(expectedRank) + " for " + layoutQStr + " layout");
        return ge::GRAPH_FAILED;
    }
    if (layoutQStr == "BSND") {
        outShape->SetDimNum(4);
        outShape->SetDim(0, queryShape->GetDim(0)); // B
        outShape->SetDim(1, queryShape->GetDim(1)); // S1
        outShape->SetDim(2, keyShape->GetDim(2));   // N2

        if (sparseIndiceShape != nullptr && sparseIndiceShape->GetShapeSize() != 0) {
            outShape->SetDim(3, sparseIndiceShape->GetDim(3)); // K
        } else {
            outShape->SetDim(3, keyShape->GetDim(1)); // S2
        }
    } else { // TND
        outShape->SetDimNum(3);
        outShape->SetDim(0, queryShape->GetDim(0)); // T1
        outShape->SetDim(1, keyShape->GetDim(1));   // N2
        if (sparseIndiceShape != nullptr && sparseIndiceShape->GetShapeSize() != 0) {
            outShape->SetDim(2, sparseIndiceShape->GetDim(2)); // K
        } else {
            outShape->SetDim(2, maxSeqlenK); // S2
        }
    }

    OP_LOGD(context->GetNodeName(), "SparseFlashMlaSoftmaxL1Norm InferShape end.");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSparseFlashMlaSoftmaxL1Norm(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1014", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{"SparseFlashMlaSoftmaxL1Norm", "InferDataType context is null."})),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter SparseFlashMlaSoftmaxL1Norm InferDataType impl.");
    context->SetOutputDataType(SOFTMAX_L1_NORM_INDEX, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "SparseFlashMlaSoftmaxL1Norm InferDataType end.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SparseFlashMlaSoftmaxL1Norm)
    .InferShape(InferShapeSparseFlashMlaSoftmaxL1Norm)
    .InferDataType(InferDataTypeSparseFlashMlaSoftmaxL1Norm);
} // namespace ops
