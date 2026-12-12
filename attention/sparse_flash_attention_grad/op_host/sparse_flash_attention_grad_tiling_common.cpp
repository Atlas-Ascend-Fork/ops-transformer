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
 * \file sparse_flash_attention_grad_tiling_common.cpp
 * \brief
 */

#include "log/log.h"
#include "sparse_flash_attention_grad_tiling_common.h"

namespace optiling {
namespace sfag {

void ReportTilingError(const char* opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName, reason.c_str()}));
}

ge::graphStatus CheckGradOutputShape(const char* opName, const gert::Shape& inputShape, const char* inputName,
                                     const gert::Shape& outputShape)
{
    if (inputShape != outputShape) {
        const auto outputName = std::string("d_") + inputName;
        OP_LOGE_FOR_INVALID_SHAPE(opName, outputName.c_str(), Ops::Base::ToString(outputShape).c_str(),
                                  Ops::Base::ToString(inputShape).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool MatchesLayoutRank(const char* opName, const char* name, const gert::Shape& shape, size_t expectedRank)
{
    if (shape.GetDimNum() == expectedRank) {
        return true;
    }
    const auto reason = "The input layout requires rank " + std::to_string(expectedRank);
    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, name, std::to_string(shape.GetDimNum()).c_str(), reason.c_str());
    return false;
}

ge::graphStatus CheckValueDtype(gert::TilingContext* context)
{
    auto valueDesc = context->GetOptionalInputDesc(static_cast<size_t>(InputIndex::VALUE));
    auto queryDesc = context->GetInputDesc(static_cast<size_t>(InputIndex::QUERY));
    OP_CHECK_IF(valueDesc == nullptr || queryDesc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "query, value",
                                                         "Missing query or value descriptor."),
                return ge::GRAPH_FAILED);
    auto valueType = valueDesc->GetDataType();
    if (valueType != ge::DT_FLOAT16 && valueType != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "value", Ops::Base::ToString(valueType).c_str(),
                                  "FP16 or BF16");
        return ge::GRAPH_FAILED;
    }
    if (valueType != queryDesc->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "value", Ops::Base::ToString(valueType).c_str(),
                                  Ops::Base::ToString(queryDesc->GetDataType()).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTndSoftmaxShape(gert::TilingContext* context, InputIndex index, const char* name,
                                            const gert::Shape& expected)
{
    auto tensor = context->GetOptionalInputShape(static_cast<size_t>(index));
    if (tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto& shape = tensor->GetStorageShape();
    if (shape.GetDimNum() != expected.GetDimNum()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), name,
                                                 std::to_string(shape.GetDimNum()).c_str(),
                                                 "TND softmax statistics require rank 3");
        return ge::GRAPH_FAILED;
    }
    if (shape != expected) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                  Ops::Base::ToString(expected).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckAttentionInShape(gert::TilingContext* context)
{
    auto attentionInShape = context->GetOptionalInputShape(static_cast<size_t>(InputIndex::ATTENTION_OUT));
    if (attentionInShape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    auto queryShape = context->GetInputShape(static_cast<size_t>(InputIndex::QUERY));
    auto valueShape = context->GetOptionalInputShape(static_cast<size_t>(InputIndex::VALUE));
    const char* valueName = valueShape == nullptr ? "out, key" : "out, value";
    if (valueShape == nullptr) {
        valueShape = context->GetInputShape(static_cast<size_t>(InputIndex::KEY));
    }
    auto attentionInShapeDim = attentionInShape->GetStorageShape().GetDimNum();
    auto queryShapeDim = queryShape->GetStorageShape().GetDimNum();
    auto valueShapeDim = valueShape->GetStorageShape().GetDimNum();
    if (attentionInShapeDim != queryShapeDim) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            Ops::Base::GetOpInfo(context).c_str(), "out, query",
            (std::string() + std::to_string(attentionInShapeDim) + ", " + std::to_string(queryShapeDim)).c_str(),
            (std::string() + "The dimnum of attentionIn " + std::to_string(attentionInShapeDim) +
             " should be equal to query " + std::to_string(queryShapeDim))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (attentionInShapeDim != valueShapeDim) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            Ops::Base::GetOpInfo(context).c_str(), valueName,
            (std::string() + std::to_string(attentionInShapeDim) + ", " + std::to_string(valueShapeDim)).c_str(),
            (std::string() + "The dimnum of attentionIn " + std::to_string(attentionInShapeDim) +
             " must match the reference tensor rank " + std::to_string(valueShapeDim))
                .c_str());
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < queryShapeDim - 1; i++) {
        if (attentionInShape->GetStorageShape().GetDim(i) != queryShape->GetStorageShape().GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                Ops::Base::GetOpInfo(context).c_str(), "out, query",
                (std::string() + std::to_string(i) + ", " +
                 std::to_string(attentionInShape->GetStorageShape().GetDim(i)) + ", " +
                 std::to_string(queryShape->GetStorageShape().GetDim(i)))
                    .c_str(),
                (std::string() + "The dim " + std::to_string(i) + " of attentionIn shape is invalid, got " +
                 std::to_string(attentionInShape->GetStorageShape().GetDim(i)) + ", should be " +
                 std::to_string(queryShape->GetStorageShape().GetDim(i)))
                    .c_str());
            return ge::GRAPH_FAILED;
        }
    }
    // check head_dim, attention D == value D
    if (attentionInShape->GetStorageShape().GetDim(queryShapeDim - 1) !=
        valueShape->GetStorageShape().GetDim(queryShapeDim - 1)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            Ops::Base::GetOpInfo(context).c_str(), valueName,
            (std::string() + std::to_string(attentionInShape->GetStorageShape().GetDim(queryShapeDim - 1)) + ", " +
             std::to_string(valueShape->GetStorageShape().GetDim(queryShapeDim - 1)))
                .c_str(),
            (std::string() + "The head_dim of attentionIn shape is invalid, got " +
             std::to_string(attentionInShape->GetStorageShape().GetDim(queryShapeDim - 1)) + ", should be " +
             std::to_string(valueShape->GetStorageShape().GetDim(queryShapeDim - 1)))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckSoftmaxDtype(gert::TilingContext* context)
{
    auto softmaxMax = context->GetOptionalInputDesc(static_cast<size_t>(InputIndex::SOFTMAX_MAX));
    auto softmaxSum = context->GetOptionalInputDesc(static_cast<size_t>(InputIndex::SOFTMAX_SUM));
    OP_CHECK_IF(softmaxMax == nullptr || softmaxSum == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "softmax_max, softmax_sum",
                                                         "softmax_max or softmax_sum is nullptr."),
                return ge::GRAPH_FAILED);

    if (softmaxMax->GetDataType() != ge::DT_FLOAT || softmaxSum->GetDataType() != ge::DT_FLOAT) {
        const bool invalidMax = softmaxMax->GetDataType() != ge::DT_FLOAT;
        auto dtype = invalidMax ? softmaxMax->GetDataType() : softmaxSum->GetDataType();
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), invalidMax ? "softmax_max" : "softmax_sum",
                                  Ops::Base::ToString(dtype).c_str(), "FLOAT");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckAttentionInDtype(gert::TilingContext* context)
{
    auto query = context->GetInputDesc(static_cast<size_t>(InputIndex::QUERY));
    auto attentionIn = context->GetOptionalInputDesc(static_cast<size_t>(InputIndex::ATTENTION_OUT));
    OP_CHECK_IF(query == nullptr || attentionIn == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "query, out",
                                                         "query or attentionIn is nullptr."),
                return ge::GRAPH_FAILED);

    if (query->GetDataType() != attentionIn->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "out",
                                  Ops::Base::ToString(attentionIn->GetDataType()).c_str(),
                                  Ops::Base::ToString(query->GetDataType()).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckTndSeqLengths(gert::TilingContext* context, int64_t& batchSize)
{
    const char* opName = context->GetNodeName();
    auto actSeqQLen = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_Q_LEN));
    auto actSeqKVLen = context->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_KV_LEN));
    if (actSeqQLen == nullptr || actSeqKVLen == nullptr) {
        const char* missing = actSeqQLen == nullptr ? "actual_seq_lengths_query" : "actual_seq_lengths_kv";
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, missing, "Both sequence length tensors are required for TND");
        return ge::GRAPH_FAILED;
    }
    if (actSeqQLen->GetDataType() != ge::DT_INT32 || actSeqKVLen->GetDataType() != ge::DT_INT32) {
        const bool invalidQuery = actSeqQLen->GetDataType() != ge::DT_INT32;
        const char* name = invalidQuery ? "actual_seq_lengths_query" : "actual_seq_lengths_kv";
        auto dtype = invalidQuery ? actSeqQLen->GetDataType() : actSeqKVLen->GetDataType();
        OP_LOGE_FOR_INVALID_DTYPE(opName, name, Ops::Base::ToString(dtype).c_str(), "INT32");
        return ge::GRAPH_FAILED;
    }
    const auto& qLenShape = actSeqQLen->GetStorageShape();
    const auto& kvLenShape = actSeqKVLen->GetStorageShape();
    if (qLenShape.GetDimNum() != 1 || kvLenShape != qLenShape || qLenShape.GetDim(DIM_0) <= 0) {
        const auto shapes = Ops::Base::ToString(qLenShape) + " and " + Ops::Base::ToString(kvLenShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "actual_seq_lengths_query, actual_seq_lengths_kv",
                                               shapes.c_str(), "TND requires two nonempty 1D tensors of equal length");
        return ge::GRAPH_FAILED;
    }
    batchSize = qLenShape.GetDim(DIM_0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckTndShapeValid(gert::TilingContext* context, int64_t t1, int64_t n1, int64_t d, int64_t d2,
                                   int64_t n2)
{
    OP_CHECK_IF(context == nullptr, ReportTilingError("SparseFlashAttentionGrad", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    auto isShapeInValid = (t1 == 0 || n1 == 0 || d == 0 || d2 == 0 || n2 == 0);
    OP_CHECK_IF(isShapeInValid,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    Ops::Base::GetOpInfo(context).c_str(), "query, key, sparse_indices, d_out, out",
                    (std::string() + std::to_string(t1) + ", " + std::to_string(n1) + ", " + std::to_string(d) + ", " +
                     std::to_string(t1) + ", " + std::to_string(n1) + ", " + std::to_string(d2))
                        .c_str(),
                    (std::string() + "input shape error, got 0 in tnd(" + std::to_string(t1) + "," +
                     std::to_string(n1) + "," + std::to_string(d) + ") or tnd(" + std::to_string(t1) + "," +
                     std::to_string(n1) + "," + std::to_string(d2) + ")")
                        .c_str()),
                return ge::GRAPH_FAILED);

    auto g = n1 / n2;
    const gert::Shape expected{n2, t1, g};
    auto ret = CheckTndSoftmaxShape(context, InputIndex::SOFTMAX_MAX, "softmax_max", expected);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = CheckTndSoftmaxShape(context, InputIndex::SOFTMAX_SUM, "softmax_sum", expected);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = CheckAttentionInShape(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtypeValid(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, ReportTilingError("SparseFlashAttentionGrad", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    auto ret = CheckSoftmaxDtype(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = CheckAttentionInDtype(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

bool IsSameShape(const gert::StorageShape* aShape, const gert::StorageShape* bShape)
{
    OP_CHECK_IF((aShape == nullptr) || (bShape == nullptr), OP_LOGW("aShape or bShape is nullptr."), return false);
    uint32_t dimSizeA = aShape->GetStorageShape().GetDimNum();
    uint32_t dimSizeB = bShape->GetStorageShape().GetDimNum();
    if (dimSizeA != dimSizeB) {
        return false;
    }

    for (uint32_t i = 0; i < dimSizeA; i++) {
        auto dimA = aShape->GetStorageShape().GetDim(i);
        auto dimB = bShape->GetStorageShape().GetDim(i);
        if (dimA != dimB) {
            return false;
        }
    }
    return true;
}

} // namespace sfag
} // namespace optiling
