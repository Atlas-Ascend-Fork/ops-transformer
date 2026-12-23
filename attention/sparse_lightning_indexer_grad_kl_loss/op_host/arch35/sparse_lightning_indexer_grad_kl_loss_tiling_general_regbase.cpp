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
 * \file sparse_lightning_indexer_grad_kl_loss_tiling_general_regbase.cpp
 * \brief
 */

#include "sparse_lightning_indexer_grad_kl_loss_tiling_general_regbase.h"
#include "op_host/tiling_templates_registry.h"
#include <tiling/tiling_api.h>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <limits>
#include <stdexcept>
#include <string>

using namespace ge;
using namespace AscendC;

namespace optiling {

static const int64_t PING_PONG_VALUE = 2L;
static const int64_t GM_ALIGN = 512;
static const int32_t FRACTAL_NUM = 16L;
static constexpr size_t WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024;
static constexpr size_t SIZE_1 = 1;
static constexpr size_t SIZE_128 = 128;
static constexpr size_t SIZE_256 = 256;
static const uint64_t DIM_NUM_0 = 0;
static const uint64_t DIM_NUM_1 = 1;
static const uint64_t DIM_NUM_2 = 2;
static const uint64_t DIM_NUM_3 = 3;

static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_33K = 33 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_128K = 128 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_512K = 512 * 1024;

static constexpr uint32_t NQUERY_SIZE_8 = 8;
static constexpr uint32_t NQUERY_SIZE_16 = 16;
static constexpr uint32_t NQUERY_SIZE_32 = 32;
static constexpr uint32_t NQUERY_SIZE_48 = 48;
static constexpr uint32_t NQUERY_SIZE_64 = 64;
static constexpr uint32_t NQUERY_SIZE_128 = 128;

static constexpr uint32_t NQUERYINDEX_SIZE_8 = 8;
static constexpr uint32_t NQUERYINDEX_SIZE_16 = 16;
static constexpr uint32_t NQUERYINDEX_SIZE_24 = 24;
static constexpr uint32_t NQUERYINDEX_SIZE_32 = 32;
static constexpr uint32_t NQUERYINDEX_SIZE_64 = 64;

static constexpr uint32_t N2_SIZE_1 = 1;
static constexpr uint32_t D_SIZE_512 = 512;
static constexpr uint32_t DINDEX_SIZE_128 = 128;
static constexpr uint32_t DROPE_SIZE_64 = 64;
static constexpr uint32_t TOPK_SIZE_2048 = 2048;
static constexpr int64_t SPARSE_MODE_SIZE_3 = 3;

template <typename T>
static auto AlignUp(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    if (num1 < 0) {
        return -(-num1 / num2) * num2;
    }
    return (num1 + num2 - 1) / num2 * num2;
}

template <typename T>
static auto AlignDown(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return num1 / num2 * num2;
}

template <typename T>
static auto CeilDivision(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T>
static auto CeilDiv(const T n1, const T n2) -> T
{
    if (n1 == 0) {
        return 0;
    }
    return (n2 != 0) ? (((n1 - 1) / n2) + 1) : n1;
}

template <typename T>
static auto CalcTailSize(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    T mod = num1 % num2;
    return mod != 0 ? mod : num2;
}

namespace {
std::string InputErrorReason(const char* format, ...) FORMAT_PRINTF(1, 2);

std::string InputErrorReason(const char* format, ...)
{
    va_list args;
    va_start(args, format);
    va_list copiedArgs;
    va_copy(copiedArgs, args);
    const int length = std::vsnprintf(nullptr, 0, format, copiedArgs);
    va_end(copiedArgs);
    if (length < 0) {
        va_end(args);
        return format;
    }
    std::vector<char> message(static_cast<size_t>(length) + 1);
    std::vsnprintf(message.data(), message.size(), format, args);
    va_end(args);
    return std::string(message.data(), static_cast<size_t>(length));
}

bool CheckInputRanks(gert::TilingContext* context, const char* layout)
{
    const size_t rank = std::string(layout) == "TND" ? 3 : 4;
    const char* names[] = {"query",          "key",         "query_index", "key_index",  "weight",
                           "sparse_indices", "softmax_max", "softmax_sum", "query_rope", "key_rope"};
    for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); ++index) {
        const auto* storageShape = context->GetOptionalInputShape(index);
        OP_CHECK_IF(storageShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), names[index]),
                    return false);
        const auto& shape = storageShape->GetStorageShape();
        const size_t expectedRank = index == WEIGHT_INPUT_INDEX ? rank - 1 : rank;
        OP_CHECK_IF(shape.GetDimNum() != expectedRank,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), names[index],
                                                 std::to_string(shape.GetDimNum()).c_str(),
                                                 std::to_string(expectedRank).c_str()),
                    return false);
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            OP_CHECK_IF(shape.GetDim(dim) <= 0,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), names[index],
                                                              Ops::Base::ToString(shape).c_str(),
                                                              "All dimensions must be positive"),
                        return false);
        }
    }
    return true;
}
} // namespace

// 比较维度数值与输入是否能够对应
ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::CheckOutPut()
{
    const uint32_t inputs[] = {QUERY_INDEX_INPUT_INDEX, KEY_INDEX_INPUT_INDEX, WEIGHT_INPUT_INDEX};
    const uint32_t outputs[] = {D_QUERY_INDEX_OUTPUT_INDEX, D_KEY_INDEX_OUTPUT_INDEX, D_WEIGHTS_OUTPUT_INDEX};
    const char* names[] = {"d_query_index", "d_key_index", "d_weight"};
    for (size_t index = 0; index < 3; ++index) {
        const auto& input = context_->GetInputShape(inputs[index])->GetStorageShape();
        const auto& output = context_->GetOutputShape(outputs[index])->GetStorageShape();
        OP_CHECK_IF(input != output,
                    OP_LOGE_FOR_INVALID_SHAPE(opName, names[index], Ops::Base::ToString(output).c_str(),
                                              Ops::Base::ToString(input).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::CheckContext()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attributes"), return ge::GRAPH_FAILED);
    size_t idx = 0;
    // 输入属性参数验证
    auto scaleValuePtr = attrs->GetAttrPointer<float>(idx++);
    auto inputLayoutPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    // idx++跳过pretoken和nexttoken
    idx++;
    idx++;
    size_t* workspaces = context_->GetWorkspaceSizes(1);

    OP_CHECK_IF(scaleValuePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "scale_value"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputLayoutPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "layout"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_mode"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);

    // 输入shape验证
    auto queryShape = context_->GetInputShape(QUERY_INPUT_INDEX);
    auto keyShape = context_->GetInputShape(KEY_INPUT_INDEX);
    auto queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX);
    auto keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX);
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX);
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX);
    auto softmaxMaxShape = context_->GetInputShape(SOFTMAX_MAX_INPUT_INDEX);
    auto softmaxSumShape = context_->GetInputShape(SOFTMAX_SUM_INPUT_INDEX);
    // 输出shape验证
    auto dQueryIndexShape = context_->GetOutputShape(D_QUERY_INDEX_OUTPUT_INDEX);
    auto dkeyIndexShape = context_->GetOutputShape(D_KEY_INDEX_OUTPUT_INDEX);
    auto dWeightsShape = context_->GetOutputShape(D_WEIGHTS_OUTPUT_INDEX);
    auto lossShape = context_->GetOutputShape(LOSS_OUTPUT_INDEX);

    OP_CHECK_IF(queryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(queryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "weight"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseIndicesShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_indices"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxMaxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_max"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxSumShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_sum"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dQueryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_query_index"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dkeyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_key_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dWeightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_weight"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(lossShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "loss"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());

    OP_CHECK_IF(
        lossShape->GetStorageShape().GetDimNum() != 1 || lossShape->GetStorageShape().GetDim(0) != 1,
        OP_LOGE_FOR_INVALID_SHAPE(opName, "loss", Ops::Base::ToString(lossShape->GetStorageShape()).c_str(), "[1]"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    size_t idx = 0;
    auto scaleValuePtr = attrs->GetAttrPointer<float>(idx++);
    auto inputLayoutPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    // idx++跳过pretoken和nexttoken
    idx++;
    idx++;
    scaleValue = *scaleValuePtr;
    inputLayout = inputLayoutPtr;
    const int64_t sparseModeValue = *sparseModePtr;
    deterministic = (context_->GetDeterministic() == 1);

    OP_CHECK_IF(sparseModeValue != SPARSE_MODE_SIZE_3,
                OP_LOGE_FOR_INVALID_VALUE(opName, "sparse_mode", std::to_string(sparseModeValue).c_str(), "3"),
                return false);
    sparseMode = sparseModeValue;
    OP_CHECK_IF(
        strcmp(inputLayout, "TND") != 0 && strcmp(inputLayout, "BSND") != 0,
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(opName, "layout", inputLayout, "Supported layouts are TND and BSND"),
        return false);
    OP_LOGD(context_, "attrs: scaleValue[%f] input_layout[%s] sparse_mode[%d].", scaleValue, inputLayout, sparseMode);

    OP_CHECK_IF(!std::isfinite(scaleValue),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "scale_value", std::to_string(scaleValue).c_str(),
                                                      "scale_value must be finite"),
                return false);
    if (!CheckInputRanks(context_, inputLayout) || CheckOutPut() == ge::GRAPH_FAILED) {
        return false;
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::GetActualSeqLenData(int64_t inputIdx, std::vector<int64_t>& res,
                                                                            int64_t& actualLen) const
{
    const char* name =
        inputIdx == ACTUAL_SEQ_LENGTHS_QUERY_INPUT_INDEX ? "actual_seq_lengths_query" : "actual_seq_lengths_key";
    const auto* tensor = context_->GetOptionalInputTensor(inputIdx);
    OP_CHECK_IF(tensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, name), return false);
    const auto& shape = tensor->GetShape().GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, name, std::to_string(shape.GetDimNum()).c_str(), "1"),
                return false);
    const int64_t seqLen = shape.GetDim(0);
    OP_CHECK_IF(seqLen <= 0 || seqLen > std::numeric_limits<int32_t>::max(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, name, Ops::Base::ToString(shape).c_str(),
                    "Sequence lengths must be a non-empty vector; batch count must fit INT32"),
                return false);
    const auto* desc = context_->GetOptionalInputDesc(inputIdx);
    OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, name), return false);
    OP_CHECK_IF(desc->GetDataType() != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(opName, name,
                                          ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(), "INT64"),
                return false);
    const auto* values = tensor->GetData<int64_t>();
    OP_CHECK_IF(values == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, name), return false);
    try {
        res.reserve(static_cast<size_t>(seqLen));
    } catch (const std::bad_alloc&) {
        const auto reason = InputErrorReason("Cannot allocate host storage for %ld sequence lengths in tiling", seqLen);
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{opName, reason.c_str()}));
        return false;
    }
    int64_t previous = 0;
    for (int64_t index = 0; index < seqLen; ++index) {
        OP_CHECK_IF(values[index] < previous || values[index] - previous > std::numeric_limits<int32_t>::max(),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, name, std::to_string(values[index]).c_str(),
                        InputErrorReason("Cumulative lengths must be nonnegative and nondecreasing; sequence length "
                                         "must fit INT32 (index=%ld, previous=%ld)",
                                         index, previous)
                            .c_str()),
                    return false);
        res.emplace_back(values[index] - previous);
        previous = values[index];
    }
    actualLen = seqLen;
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::AnalyzeDimLayout(
    const gert::Shape& queryShape, const gert::Shape& keyShape, const gert::Shape& queryIndexShape,
    const gert::Shape& topKShape, size_t layoutLen, const gert::Shape& queryRopeShape, const gert::Shape& keyRopeShape)
{
    // dRopeSize的确定，有queryRopeShape 和 keyRopeShape
    if (layoutLen == 3UL) {
        if (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') {
            int64_t actualSeqQLen = 0;
            int64_t actualSeqKLen = 0;
            int64_t t1Size = queryShape.GetDim(0); // TND只有三个数值 T:0 N:1 D:2
            int64_t t2Size = keyShape.GetDim(0);
            this->t1Size = t1Size;
            this->t2Size = t2Size;
            actualSeqLenData.clear();
            actualSeqLenKData.clear();
            if (!GetActualSeqLenData(ACTUAL_SEQ_LENGTHS_QUERY_INPUT_INDEX, actualSeqLenData, actualSeqQLen) ||
                !GetActualSeqLenData(ACTUAL_SEQ_LENGTHS_KEY_INPUT_INDEX, actualSeqLenKData, actualSeqKLen)) {
                return false;
            }
            OP_CHECK_IF(actualSeqQLen != actualSeqKLen,
                        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                            opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                            (std::to_string(actualSeqQLen) + ", " + std::to_string(actualSeqKLen)).c_str(),
                            "Query and key sequence length vectors must have the same number of elements"),
                        return false);
            // 校验actualQ 对应每一个元素是否大于 actualK ，大于则拦截
            for (int i = 0; i < actualSeqQLen; i++) {
                OP_CHECK_IF(
                    actualSeqLenData[i] > actualSeqLenKData[i],
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                        (std::to_string(actualSeqLenData[i]) + ", " + std::to_string(actualSeqLenKData[i])).c_str(),
                        "For each batch, query sequence length must not exceed key sequence length"),
                    return false);
            }
            bSize = actualSeqQLen;
            accumS1 = std::accumulate(actualSeqLenData.begin(), actualSeqLenData.begin() + actualSeqQLen, 0LL);
            accumS2 = std::accumulate(actualSeqLenKData.begin(), actualSeqLenKData.begin() + actualSeqKLen, 0LL);
            OP_CHECK_IF(
                t1Size < accumS1 || t2Size < accumS2,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                    (std::to_string(accumS1) + ", " + std::to_string(accumS2)).c_str(),
                    InputErrorReason("Cumulative query/key sequence lengths must not exceed tensor T1=%ld and T2=%ld",
                                     t1Size, t2Size)
                        .c_str()),
                return false);
            OP_CHECK_IF(accumS1 <= 0 || accumS2 <= 0,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                            (std::to_string(accumS1) + ", " + std::to_string(accumS2)).c_str(),
                            "The total number of active query and key tokens must be positive"),
                        return false);
            realT1Size = accumS1;
            maxS1Val = *std::max_element(actualSeqLenData.begin(), actualSeqLenData.end());
            maxS2Val = *std::max_element(actualSeqLenKData.begin(), actualSeqLenKData.end());
            s1Size = maxS1Val;
            s2Size = maxS2Val;
            OP_CHECK_IF(
                s1Size > s2Size || t1Size > t2Size || accumS1 > accumS2,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "query, key",
                    (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape)).c_str(),
                    "Query sequence length and total token count must not exceed the corresponding key lengths"),
                return false);
            n2Size = keyShape.GetDim(1);
            gSizeQuery = queryShape.GetDim(1) / n2Size;
            gSizeQueryIndex = queryIndexShape.GetDim(1) / n2Size;
            dSizeQuery = queryShape.GetDim(2);
            dSizeQueryIndex = queryIndexShape.GetDim(2);
            kSize = topKShape.GetDim(2);
            OP_CHECK_IF(
                topKShape.GetDim(layoutLen - 1) <= 0 || topKShape.GetDim(layoutLen - 1) > BUFFER_SIZE_BYTE_8K ||
                    topKShape.GetDim(layoutLen - 1) % BUFFER_SIZE_BYTE_1K != 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "topK must be a positive multiple of 1024 and at most 8192"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            OP_CHECK_IF((gSizeQuery == NQUERY_SIZE_48 && gSizeQueryIndex != NQUERYINDEX_SIZE_24) ||
                            (gSizeQueryIndex == NQUERYINDEX_SIZE_24 && gSizeQuery != NQUERY_SIZE_48),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_index",
                            (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(queryIndexShape)).c_str(),
                            "48 query heads and 24 query_index heads must be used together"),
                        return false);
            if (hasRope) {
                dQueryRopeSize = queryRopeShape.GetDim(2);
                dKeyRopeSize = keyRopeShape.GetDim(2);
            }
            sliGradkllossBaseParams_->set_t1Size(t1Size);
            sliGradkllossBaseParams_->set_t2Size(t2Size);
            OP_LOGD(context_, "TND dim: T1[%ld] actual[%ld] pad[%ld], T2[%ld] actual[%ld] pad[%ld], aiv cores=%u",
                    t1Size, accumS1, t1Size - accumS1, t2Size, accumS2, t2Size - accumS2, aivNum);
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_TND;
        }
    } else if (layoutLen == 4UL) {
        if (inputLayout[0] == 'B' && inputLayout[1] == 'S' && inputLayout[2] == 'N' && inputLayout[3] == 'D') {
            OP_CHECK_IF(queryShape.GetDim(0) > std::numeric_limits<int32_t>::max() ||
                            queryShape.GetDim(1) > std::numeric_limits<int32_t>::max() ||
                            keyShape.GetDim(1) > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, key",
                            (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape)).c_str(),
                            "BSND batch and sequence dimensions must fit INT32"),
                        return false);
            bSize = queryShape.GetDim(0);
            s1Size = queryShape.GetDim(1);
            s2Size = keyShape.GetDim(1);
            n2Size = keyShape.GetDim(2);
            OP_CHECK_IF(
                s1Size > s2Size,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "query, key",
                    (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape)).c_str(),
                    "Query sequence length and total token count must not exceed the corresponding key lengths"),
                return false);
            gSizeQuery = queryShape.GetDim(2) / n2Size;
            gSizeQueryIndex = queryIndexShape.GetDim(2) / n2Size;
            dSizeQuery = queryShape.GetDim(3);
            dSizeQueryIndex = queryIndexShape.GetDim(3);
            kSize = topKShape.GetDim(3);
            OP_CHECK_IF(
                topKShape.GetDim(layoutLen - 1) <= 0 || topKShape.GetDim(layoutLen - 1) > BUFFER_SIZE_BYTE_8K ||
                    topKShape.GetDim(layoutLen - 1) % BUFFER_SIZE_BYTE_1K != 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "topK must be a positive multiple of 1024 and at most 8192"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            OP_CHECK_IF((gSizeQuery == NQUERY_SIZE_48 && gSizeQueryIndex != NQUERYINDEX_SIZE_24) ||
                            (gSizeQueryIndex == NQUERYINDEX_SIZE_24 && gSizeQuery != NQUERY_SIZE_48),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_index",
                            (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(queryIndexShape)).c_str(),
                            "48 query heads and 24 query_index heads must be used together"),
                        return false);
            if (hasRope) {
                dQueryRopeSize = queryRopeShape.GetDim(3);
                dKeyRopeSize = keyRopeShape.GetDim(3);
            }
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_BSND;
        }
    } else {
        return false;
    }

    return true;
}

// 对每一个输入参数的变量类型进行对比校验
bool SparseLightningIndexerGradKLLossTilingBaseRegbase::AnalyzeDtype()
{
    const char* names[] = {"query",          "key",         "query_index", "key_index",  "weight",
                           "sparse_indices", "softmax_max", "softmax_sum", "query_rope", "key_rope"};
    for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); ++index) {
        const auto* desc = context_->GetOptionalInputDesc(index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, names[index]), return false);
        const auto dtype = desc->GetDataType();
        const bool valid = index == SPARSE_INDICES_INPUT_INDEX ?
                               dtype == ge::DT_INT32 :
                               ((index == SOFTMAX_MAX_INPUT_INDEX || index == SOFTMAX_SUM_INPUT_INDEX) ?
                                    dtype == ge::DT_FLOAT :
                                    (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 ||
                                     (index == WEIGHT_INPUT_INDEX && dtype == ge::DT_FLOAT)));
        const char* supported =
            index == SPARSE_INDICES_INPUT_INDEX ?
                "INT32" :
                ((index == SOFTMAX_MAX_INPUT_INDEX || index == SOFTMAX_SUM_INPUT_INDEX) ?
                     "FLOAT32" :
                     (index == WEIGHT_INPUT_INDEX ? "FLOAT16, BF16 or FLOAT32" : "FLOAT16 or BF16"));
        OP_CHECK_IF(!valid,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        opName, names[index], ge::TypeUtils::DataTypeToSerialString(dtype).c_str(), supported),
                    return false);
    }
    const auto queryDtype = context_->GetInputDesc(QUERY_INPUT_INDEX)->GetDataType();
    const auto keyDtype = context_->GetInputDesc(KEY_INPUT_INDEX)->GetDataType();
    const auto queryIndexDtype = context_->GetInputDesc(QUERY_INDEX_INPUT_INDEX)->GetDataType();
    const auto keyIndexDtype = context_->GetInputDesc(KEY_INDEX_INPUT_INDEX)->GetDataType();
    const auto weightsDtype = context_->GetInputDesc(WEIGHT_INPUT_INDEX)->GetDataType();
    OP_CHECK_IF(queryDtype != keyDtype || queryDtype != queryIndexDtype || queryDtype != keyIndexDtype ||
                    (weightsDtype != queryDtype && weightsDtype != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    opName, "query, key, query_index, key_index, weight",
                    (ge::TypeUtils::DataTypeToSerialString(queryDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(keyDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(queryIndexDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(keyIndexDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(weightsDtype))
                        .c_str(),
                    "query, key and both index tensors must have the same dtype; weight must match or be FLOAT32"),
                return false);
    const auto* sinksShape = context_->GetOptionalInputShape(SINKS_INPUT_INDEX);
    if (sinksShape != nullptr && sinksShape->GetStorageShape().GetDimNum() != 0) {
        const auto* desc = context_->GetOptionalInputDesc(SINKS_INPUT_INDEX);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sinks"), return false);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(
                        opName, "sinks", ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(), "FLOAT32"),
                    return false);
    }
    const ge::DataType expected[] = {queryDtype, queryDtype, weightsDtype, ge::DT_FLOAT};
    const char* outputNames[] = {"d_query_index", "d_key_index", "d_weight", "loss"};
    for (size_t index = 0; index < 4; ++index) {
        const auto* desc = context_->GetOutputDesc(index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, outputNames[index]), return false);
        OP_CHECK_IF(desc->GetDataType() != expected[index],
                    OP_LOGE_FOR_INVALID_DTYPE(opName, outputNames[index],
                                              ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                              ge::TypeUtils::DataTypeToSerialString(expected[index]).c_str()),
                    return false);
    }
    return true;
}

// 输入shape进行交叉验证，防止数据错误输入
bool SparseLightningIndexerGradKLLossTilingBaseRegbase::CrossShapeVerify(const gert::Shape& queryRopeShape,
                                                                         const gert::Shape& keyRopeShape)
{
    auto queryShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto keyShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();
    auto softmaxMaxShape = context_->GetInputShape(SOFTMAX_MAX_INPUT_INDEX)->GetStorageShape();
    auto softmaxSumShape = context_->GetInputShape(SOFTMAX_SUM_INPUT_INDEX)->GetStorageShape();
    if (std::string(inputLayout) == "TND") {
        OP_CHECK_IF(sparseIndicesShape.GetDim(0) != queryShape.GetDim(0) ||
                        sparseIndicesShape.GetDim(1) != keyIndexShape.GetDim(1),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices",
                                                          Ops::Base::ToString(sparseIndicesShape).c_str(),
                                                          "For TND, shape must be [query T1, key_index Nidx2, topK]"),
                    return false);
    } else {
        OP_CHECK_IF(sparseIndicesShape.GetDim(0) != queryShape.GetDim(0) ||
                        sparseIndicesShape.GetDim(1) != queryShape.GetDim(1) ||
                        sparseIndicesShape.GetDim(2) != keyIndexShape.GetDim(2),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "sparse_indices", Ops::Base::ToString(sparseIndicesShape).c_str(),
                        "For BSND, shape must be [query B, query S1, key_index Nidx2, topK]"),
                    return false);
    }
    const size_t rank = queryShape.GetDimNum();
    const int64_t queryHeads = queryShape.GetDim(rank - 2);
    OP_CHECK_IF(softmaxMaxShape.GetDim(rank - 1) != queryHeads || softmaxSumShape.GetDim(rank - 1) != queryHeads,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "query, softmax_max, softmax_sum",
                    (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(softmaxMaxShape) + "; " +
                     Ops::Base::ToString(softmaxSumShape))
                        .c_str(),
                    "With one key head, the last softmax dimension must equal the query head count"),
                return false);
    // 校验sinks：若存在，须为1维且dim[0]=N1（query的N维度）
    auto sinksShape = context_->GetOptionalInputShape(SINKS_INPUT_INDEX);
    if (sinksShape != nullptr && sinksShape->GetStorageShape().GetDimNum() != 0) {
        auto& sinksStorageShape = sinksShape->GetStorageShape();
        int64_t n1Len = (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') ?
                            queryShape.GetDim(DIM_NUM_1) :
                            queryShape.GetDim(DIM_NUM_2);
        OP_CHECK_IF(sinksStorageShape.GetDimNum() != DIM_NUM_1 || sinksStorageShape.GetDim(DIM_NUM_0) != n1Len,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "sinks", Ops::Base::ToString(sinksStorageShape).c_str(),
                        InputErrorReason("sinks dim[0] must equal N1(%ld), but got shape with dimNum(%lu) dim[0](%ld).",
                                         n1Len, sinksStorageShape.GetDimNum(), sinksStorageShape.GetDim(DIM_NUM_0))
                            .c_str()),
                    return false);
    }
    // 下面数字对应shape输入位置
    if (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') {
        int64_t t1Len = queryShape[0];
        int64_t n1Len = queryShape[1];
        int64_t n1indexLen = queryIndexShape[1];
        int64_t t2Len = keyShape[0];
        int64_t n2Len = keyShape[1];
        // 验证T1
        OP_CHECK_IF(
            queryIndexShape[0] != t1Len || weightsShape[0] != t1Len || softmaxMaxShape[1] != t1Len ||
                softmaxSumShape[1] != t1Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, query_index, weight, softmax_max, softmax_sum",
                (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(queryIndexShape) + "; " +
                 Ops::Base::ToString(weightsShape) + "; " + Ops::Base::ToString(softmaxMaxShape) + "; " +
                 Ops::Base::ToString(softmaxSumShape))
                    .c_str(),
                InputErrorReason(
                    "CrossShapeVerify T1 is failed, the value of query[0], query_index[0], weights[0], softmax_max[1] \
                and softmax_sum[1] are respectively (%ld), (%ld), (%ld), (%ld), (%ld). Their values should be equal.",
                    queryShape[0], queryIndexShape[0], weightsShape[0], softmaxMaxShape[1], softmaxSumShape[1])
                    .c_str()),
            return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(
            queryShape[1] != NQUERY_SIZE_32 && queryShape[1] != NQUERY_SIZE_48 && queryShape[1] != NQUERY_SIZE_64 &&
                queryShape[1] != NQUERY_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "query", Ops::Base::ToString(queryShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, shape N of query must be one of the {32, 48, 64, 128}, "
                                 "but the value of query[1] is (%ld)",
                                 queryShape[1])
                    .c_str()),
            return false);
        // 验证N Index数字是否正确
        OP_CHECK_IF(queryIndexShape[1] != NQUERYINDEX_SIZE_8 && queryIndexShape[1] != NQUERYINDEX_SIZE_16 &&
                        queryIndexShape[1] != NQUERYINDEX_SIZE_24 && queryIndexShape[1] != NQUERYINDEX_SIZE_32 &&
                        queryIndexShape[1] != NQUERYINDEX_SIZE_64,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape N of query_index must be one of the {8, 16, 24, 32, 64}, "
                            "but the value of query_index[1] is (%ld).",
                            queryIndexShape[1])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            weightsShape[1] != NQUERYINDEX_SIZE_8 && weightsShape[1] != NQUERYINDEX_SIZE_16 &&
                weightsShape[1] != NQUERYINDEX_SIZE_24 && weightsShape[1] != NQUERYINDEX_SIZE_32 &&
                weightsShape[1] != NQUERYINDEX_SIZE_64,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "weight", Ops::Base::ToString(weightsShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, shape N of weights must be one of the {8, 16, 24, 32, 64}, "
                                 "but the value of weights[1] is (%ld).",
                                 weightsShape[1])
                    .c_str()),
            return false);
        // 验证N Index
        OP_CHECK_IF(queryIndexShape[1] != weightsShape[1],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, weight",
                        (Ops::Base::ToString(queryIndexShape) + "; " + Ops::Base::ToString(weightsShape)).c_str(),
                        InputErrorReason("CrossShapeVerify N index is failed, the value of query_index[1] and "
                                         "weights[1] are respectively (%ld), (%ld). Their values should be equal.",
                                         queryIndexShape[1], weightsShape[1])
                            .c_str()),
                    return false);
        // 验证T2
        OP_CHECK_IF(keyIndexShape[0] != keyShape[0],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "key, key_index",
                        (Ops::Base::ToString(keyShape) + "; " + Ops::Base::ToString(keyIndexShape)).c_str(),
                        InputErrorReason("CrossShapeVerify T2 is failed, the value of key[0] and key_index[0] "
                                         "are respectively (%ld), (%ld). Their values should be equal.",
                                         keyShape[0], keyIndexShape[0])
                            .c_str()),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyShape[1] != N2_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "key", Ops::Base::ToString(keyShape).c_str(),
                        InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of key[1] is (%ld).",
                                         keyShape[1])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of key_index[1] is (%ld).",
                                 keyIndexShape[1])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            softmaxMaxShape[0] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "softmax_max", Ops::Base::ToString(softmaxMaxShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of softmax_max[0] is (%ld).",
                                 softmaxMaxShape[0])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            softmaxSumShape[0] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "softmax_sum", Ops::Base::ToString(softmaxSumShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of softmax_sum[0] is (%ld).",
                                 softmaxSumShape[0])
                    .c_str()),
            return false);
        // 验证N2
        OP_CHECK_IF(
            keyIndexShape[1] != keyShape[1] || softmaxMaxShape[0] != keyShape[1] || softmaxSumShape[0] != keyShape[1],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "key, key_index, softmax_max, softmax_sum",
                (Ops::Base::ToString(keyShape) + "; " + Ops::Base::ToString(keyIndexShape) + "; " +
                 Ops::Base::ToString(softmaxMaxShape) + "; " + Ops::Base::ToString(softmaxSumShape))
                    .c_str(),
                InputErrorReason("CrossShapeVerify N2 is failed, the value of key[1], key_index[1], softmax_max[0] and "
                                 "softmax_sum[0] "
                                 "are respectively (%ld), (%ld), (%ld), (%ld). Their values should be equal.",
                                 keyShape[1], keyIndexShape[1], softmaxMaxShape[0], softmaxSumShape[0])
                    .c_str()),
            return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryShape[2] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query", Ops::Base::ToString(queryShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape D of query must be 512, but the value of query[2] is (%ld)",
                            queryShape[2])
                            .c_str()),
                    return false);
        OP_CHECK_IF(keyShape[2] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "key", Ops::Base::ToString(keyShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape D of key must be 512, but the value of key[2] is (%ld)",
                            keyShape[2])
                            .c_str()),
                    return false);
        OP_CHECK_IF(queryIndexShape[2] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                        InputErrorReason("CrossShapeVerify failed, shape D of query_index must be 128, but the value "
                                         "of query_index[2] is (%ld)",
                                         queryIndexShape[2])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[2] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                InputErrorReason(
                    "CrossShapeVerify failed, shape D of key_index must be 128, but the value of key_index[2] is (%ld)",
                    keyIndexShape[2])
                    .c_str()),
            return false);
        // 验证D
        OP_CHECK_IF(
            keyShape[2] != queryShape[2],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, key", (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape)).c_str(),
                InputErrorReason("CrossShapeVerify query-key shape D is failed, the value of query[2] and "
                                 "key[2] are respectively (%ld), (%ld). Their values should be equal.",
                                 queryShape[2], keyShape[2])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            queryIndexShape[2] != keyIndexShape[2],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query_index, key_index",
                (Ops::Base::ToString(queryIndexShape) + "; " + Ops::Base::ToString(keyIndexShape)).c_str(),
                InputErrorReason("CrossShapeVerify query-key_index shape D is failed, the value of query_index[2] and "
                                 "key_index[2] are respectively (%ld), (%ld). Their values should be equal.",
                                 queryIndexShape[2], keyIndexShape[2])
                    .c_str()),
            return false);
        // 验证ROPE是否使能
        OP_CHECK_IF(hasRope == 0, OP_LOGE_WITH_INVALID_INPUT(opName, "query_rope and key_rope"), return false);
        if (hasRope) {
            // 验证queryrope
            OP_CHECK_IF(
                queryRopeShape[0] != t1Len || queryRopeShape[1] != n1Len,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                    InputErrorReason(
                        "CrossShapeVerify query_rope is failed, the value of query_rope[0] is (%ld), it should be equal to tlSize(%ld). \
                    the value of query_rope[1] is (%ld), it should be equal to nQuerySize(%ld).",
                        queryRopeShape[0], t1Len, queryRopeShape[1], n1Len)
                        .c_str()),
                return false);
            // 验证keyrope
            OP_CHECK_IF(
                keyRopeShape[0] != t2Len || keyRopeShape[1] != n2Len,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                    InputErrorReason(
                        "CrossShapeVerify key_rope is failed, the value of key_rope[0] is (%ld), it should be equal to t2Size(%ld). \
                    the value of key_rope[1] is (%ld), it should be equal to n2Size(%ld)",
                        keyRopeShape[0], t2Len, keyRopeShape[1], n2Len)
                        .c_str()),
                return false);
            // 验证rope D 数字是否正确
            OP_CHECK_IF(queryRopeShape[2] != DROPE_SIZE_64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                            InputErrorReason("CrossShapeVerify failed, shape D of query_rope must be 64, but "
                                             "the value of query_rope[2] is (%ld).",
                                             queryRopeShape[2])
                                .c_str()),
                        return false);
            OP_CHECK_IF(keyRopeShape[2] != DROPE_SIZE_64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                            InputErrorReason("CrossShapeVerify failed, shape D of key_rope must be 64, but the value "
                                             "of key_rope[2] is (%ld).",
                                             keyRopeShape[2])
                                .c_str()),
                        return false);
            // 验证rope D
            OP_CHECK_IF(queryRopeShape[2] != keyRopeShape[2],
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query_rope, key_rope",
                            (Ops::Base::ToString(queryRopeShape) + "; " + Ops::Base::ToString(keyRopeShape)).c_str(),
                            InputErrorReason("CrossShapeVerify query_rope D is not equal to key_rope D, the "
                                             "value of query_rope[2] and key_rope[2] is (%ld), (%ld).",
                                             queryRopeShape[2], keyRopeShape[2])
                                .c_str()),
                        return false);
        }
    } else if (inputLayout[0] == 'B' && inputLayout[1] == 'S' && inputLayout[2] == 'N' && inputLayout[3] == 'D') {
        int64_t bLen = queryShape[0];
        int64_t s1Len = queryShape[1];
        int64_t n1Len = queryShape[2];
        int64_t n1indexLen = queryIndexShape[2];
        int64_t s2Len = keyShape[1];
        int64_t n2Len = keyShape[2];

        // 验证B
        OP_CHECK_IF(
            queryIndexShape[0] != bLen || weightsShape[0] != bLen || softmaxMaxShape[0] != bLen ||
                softmaxSumShape[0] != bLen || keyShape[0] != bLen || keyIndexShape[0] != bLen ||
                sparseIndicesShape[0] != bLen,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, key, query_index, key_index, weight, softmax_max, softmax_sum, sparse_indices",
                (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape) + "; " +
                 Ops::Base::ToString(queryIndexShape) + "; " + Ops::Base::ToString(keyIndexShape) + "; " +
                 Ops::Base::ToString(weightsShape) + "; " + Ops::Base::ToString(softmaxMaxShape) + "; " +
                 Ops::Base::ToString(softmaxSumShape) + "; " + Ops::Base::ToString(sparseIndicesShape))
                    .c_str(),
                InputErrorReason(
                    "CrossShapeVerify shape B is failed, the value of query[0], key[0], query_index[0], key_index[0], weights[0], softmax_max[0], softmax_sum[0] and sparse_indices[0] are respectively (%ld), (%ld), (%ld), (%ld), (%ld), (%ld), (%ld), (%ld).\
                 Their values should be equal.",
                    queryShape[0], keyShape[0], queryIndexShape[0], keyIndexShape[0], weightsShape[0],
                    softmaxMaxShape[0], softmaxSumShape[0], sparseIndicesShape[0])
                    .c_str()),
            return false);
        // 验证s1
        OP_CHECK_IF(
            queryIndexShape[1] != s1Len || weightsShape[1] != s1Len || softmaxMaxShape[2] != s1Len ||
                softmaxSumShape[2] != s1Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, query_index, weight, softmax_max, softmax_sum",
                (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(queryIndexShape) + "; " +
                 Ops::Base::ToString(weightsShape) + "; " + Ops::Base::ToString(softmaxMaxShape) + "; " +
                 Ops::Base::ToString(softmaxSumShape))
                    .c_str(),
                InputErrorReason(
                    "CrossShapeVerify S1 is failed, the value of query[1], query_index[1], weights[1], softmax_max[2] \
                 and softmax_sum[2] are respectively (%ld), (%ld), (%ld), (%ld), (%ld). Their values should be equal.",
                    queryShape[1], queryIndexShape[1], weightsShape[1], softmaxMaxShape[2], softmaxSumShape[2])
                    .c_str()),
            return false);
        // 验证s2
        OP_CHECK_IF(
            keyIndexShape[1] != s2Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "key, key_index",
                (Ops::Base::ToString(keyShape) + "; " + Ops::Base::ToString(keyIndexShape)).c_str(),
                InputErrorReason("CrossShapeVerify shape S2 is failed, the value of key[1] and key_index[1] are "
                                 "respectively (%ld), (%ld). Their values should be equal.",
                                 keyShape[1], keyIndexShape[1])
                    .c_str()),
            return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(
            queryShape[2] != NQUERY_SIZE_32 && queryShape[2] != NQUERY_SIZE_48 && queryShape[2] != NQUERY_SIZE_64 &&
                queryShape[2] != NQUERY_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "query", Ops::Base::ToString(queryShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, shape N of query must be one of the {32, 48, 64, 128}, "
                                 "but the value of query[2] is (%ld)",
                                 queryShape[2])
                    .c_str()),
            return false);
        // 验证N Index数字是否正确
        OP_CHECK_IF(queryIndexShape[2] != NQUERYINDEX_SIZE_8 && queryIndexShape[2] != NQUERYINDEX_SIZE_16 &&
                        queryIndexShape[2] != NQUERYINDEX_SIZE_24 && queryIndexShape[2] != NQUERYINDEX_SIZE_32 &&
                        queryIndexShape[2] != NQUERYINDEX_SIZE_64,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape N of query_index must be one of the {8, 16, 24, 32, 64}, "
                            "but the value of query_index[2] is (%ld).",
                            queryIndexShape[2])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            weightsShape[2] != NQUERYINDEX_SIZE_8 && weightsShape[2] != NQUERYINDEX_SIZE_16 &&
                weightsShape[2] != NQUERYINDEX_SIZE_24 && weightsShape[2] != NQUERYINDEX_SIZE_32 &&
                weightsShape[2] != NQUERYINDEX_SIZE_64,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "weight", Ops::Base::ToString(weightsShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, shape N of weights must be one of the {8, 16, 24, 32, 64}, "
                                 "but the value of weights[2] is (%ld).",
                                 weightsShape[2])
                    .c_str()),
            return false);
        // 验证N Index
        OP_CHECK_IF(queryIndexShape[2] != weightsShape[2],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, weight",
                        (Ops::Base::ToString(queryIndexShape) + "; " + Ops::Base::ToString(weightsShape)).c_str(),
                        InputErrorReason("CrossShapeVerify N index is failed, the value of query_index[2] and "
                                         "weights[2] are respectively (%ld), (%ld). Their values should be equal.",
                                         queryIndexShape[2], weightsShape[2])
                            .c_str()),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyShape[2] != N2_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "key", Ops::Base::ToString(keyShape).c_str(),
                        InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of key[2] is (%ld).",
                                         keyShape[2])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[2] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of key_index[2] is (%ld).",
                                 keyIndexShape[2])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            softmaxMaxShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "softmax_max", Ops::Base::ToString(softmaxMaxShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of softmax_max[1] is (%ld).",
                                 softmaxMaxShape[1])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            softmaxSumShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "softmax_sum", Ops::Base::ToString(softmaxSumShape).c_str(),
                InputErrorReason("CrossShapeVerify failed, N2 must be 1, but the value of softmax_sum[1] is (%ld).",
                                 softmaxSumShape[1])
                    .c_str()),
            return false);
        // 验证N2
        OP_CHECK_IF(keyIndexShape[2] != n2Len || softmaxMaxShape[1] != n2Len || softmaxSumShape[1] != n2Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "key, key_index, softmax_max, softmax_sum",
                        (Ops::Base::ToString(keyShape) + "; " + Ops::Base::ToString(keyIndexShape) + "; " +
                         Ops::Base::ToString(softmaxMaxShape) + "; " + Ops::Base::ToString(softmaxSumShape))
                            .c_str(),
                        InputErrorReason(
                            "CrossShapeVerify N2 is failed, the value of key[2], key_index[2], softmax_max[1] and "
                            "softmax_sum[1] are respectively (%ld), (%ld), (%ld), (%ld). Their values should be equal.",
                            keyShape[2], keyIndexShape[2], softmaxMaxShape[1], softmaxSumShape[1])
                            .c_str()),
                    return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryShape[3] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query", Ops::Base::ToString(queryShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape D of query must be 512, but the value of query[3] is (%ld)",
                            queryShape[3])
                            .c_str()),
                    return false);
        OP_CHECK_IF(keyShape[3] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "key", Ops::Base::ToString(keyShape).c_str(),
                        InputErrorReason(
                            "CrossShapeVerify failed, shape D of key must be 512, but the value of key[3] is (%ld)",
                            keyShape[3])
                            .c_str()),
                    return false);
        OP_CHECK_IF(queryIndexShape[3] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                        InputErrorReason("CrossShapeVerify failed, shape D of query_index must be 128, but the value "
                                         "of query_index[3] is (%ld)",
                                         queryIndexShape[3])
                            .c_str()),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[3] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                InputErrorReason(
                    "CrossShapeVerify failed, shape D of key_index must be 128, but the value of key_index[3] is (%ld)",
                    keyIndexShape[3])
                    .c_str()),
            return false);
        // 验证D
        OP_CHECK_IF(
            keyShape[3] != queryShape[3],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, key", (Ops::Base::ToString(queryShape) + "; " + Ops::Base::ToString(keyShape)).c_str(),
                InputErrorReason("CrossShapeVerify query-key shape D is failed, the value of query[3] and "
                                 "key[3] are respectively (%ld), (%ld). Their values should be equal.",
                                 queryShape[3], keyShape[3])
                    .c_str()),
            return false);
        OP_CHECK_IF(
            queryIndexShape[3] != keyIndexShape[3],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query_index, key_index",
                (Ops::Base::ToString(queryIndexShape) + "; " + Ops::Base::ToString(keyIndexShape)).c_str(),
                InputErrorReason("CrossShapeVerify query-key_index shape D is Failed, the value of query_index[3] and "
                                 "key_index[3] are respectively (%ld), (%ld). Their values should be equal.",
                                 queryIndexShape[3], keyIndexShape[3])
                    .c_str()),
            return false);
        // 验证ROPE是否使能
        OP_CHECK_IF(hasRope == 0, OP_LOGE_WITH_INVALID_INPUT(opName, "query_rope and key_rope"), return false);
        if (hasRope) {
            // 验证queryrope
            OP_CHECK_IF(
                queryRopeShape[0] != bLen || queryRopeShape[1] != s1Len || queryRopeShape[2] != n1Len,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                    InputErrorReason(
                        "CrossShapeVerify query_rope is failed, the value of query_rope[0] is (%ld), it should be equal to bSize(%ld). \
                    the value of query_rope[1] is (%ld), it should be equal to s1Size(%ld), the value of query_rope[2] is (%ld), it should be equal to nQuerySize(%ld).",
                        queryRopeShape[0], bLen, queryRopeShape[1], s1Len, queryRopeShape[2], n1Len)
                        .c_str()),
                return false);
            // 验证keyrope
            OP_CHECK_IF(
                keyRopeShape[0] != bLen || keyRopeShape[1] != s2Len || keyRopeShape[2] != n2Len,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                    InputErrorReason(
                        "CrossShapeVerify key_rope is failed, the value of key_rope[0] is (%ld), it should be equal to bSize(%ld), the value of key_rope[1] is (%ld), it should be equal to s2Size(%ld). \
                    the value of key_rope[2] is (%ld), it should be equal to n2Size(%ld)",
                        keyRopeShape[0], bLen, keyRopeShape[1], s2Len, keyRopeShape[2], n2Len)
                        .c_str()),
                return false);
            // 验证rope D 数字是否正确
            OP_CHECK_IF(queryRopeShape[3] != DROPE_SIZE_64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                            InputErrorReason("CrossShapeVerify failed, shape D of query_rope  must be 64, but "
                                             "the value of query_rope[3] is (%ld).",
                                             queryRopeShape[3])
                                .c_str()),
                        return false);
            OP_CHECK_IF(keyRopeShape[3] != DROPE_SIZE_64,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                            InputErrorReason("CrossShapeVerify failed, shape D of key_rope must be 64, but the value "
                                             "of key_rope[3] is (%ld).",
                                             keyRopeShape[3])
                                .c_str()),
                        return false);
            // 验证rope D
            OP_CHECK_IF(queryRopeShape[3] != keyRopeShape[3],
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query_rope, key_rope",
                            (Ops::Base::ToString(queryRopeShape) + "; " + Ops::Base::ToString(keyRopeShape)).c_str(),
                            InputErrorReason("CrossShapeVerify query_rope D is not equal to key_rope D, the "
                                             "value of queryRope[3] and keyRope[3] is (%ld), (%ld).",
                                             queryRopeShape[3], keyRopeShape[3])
                                .c_str()),
                        return false);
        }
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::AnalyzeLayout()
{
    auto& queryShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto& keyShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto& queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto& keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto& topKShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();

    const auto& queryRopeShape = context_->GetOptionalInputShape(QUERY_ROPE_INPUT_INDEX)->GetStorageShape();
    const auto& keyRopeShape = context_->GetOptionalInputShape(KEY_ROPE_INPUT_INDEX)->GetStorageShape();
    hasRope = true;
    const size_t layoutLen = strlen(inputLayout);
    OP_CHECK_IF(!CrossShapeVerify(queryRopeShape, keyRopeShape),
                OP_LOGE_WITHOUT_REPORT(opName, "CrossShapeVerify Failed"), return false);
    OP_CHECK_IF(
        !AnalyzeDimLayout(queryShape, keyShape, queryIndexShape, topKShape, layoutLen, queryRopeShape, keyRopeShape),
        OP_LOGE_WITHOUT_REPORT(opName, "Layout %s data analyze failed.", inputLayout), return false);

    auto sinksShape = context_->GetOptionalInputShape(SINKS_INPUT_INDEX);
    hasSink = (sinksShape != nullptr && sinksShape->GetStorageShape().GetDimNum() != 0);
    return true;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const SparseLightningIndexerGradKLLossCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(opName, "compileInfoPtr is null."), return ge::GRAPH_FAILED);
        aivNum = compileInfoPtr->aivNum;
        aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0cSize = compileInfoPtr->l0cSize;
        l2CacheSize = compileInfoPtr->l2CacheSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aivNum = ascendcPlatform.GetCoreNumAiv();
        aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
    }
    OP_LOGI(context_, "get platform from compileInfo.aivNum(%u) aicNum(%u) ubSize(%lu) l1Size(%lu) l0cSize(%lu).",
            aivNum, aicNum, aicoreParams_.ubSize, aicoreParams_.l1Size, aicoreParams_.l0cSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::GetShapeAttrsInfo()
{
    opName = context_->GetNodeName();
    OP_LOGD(opName, "TilingContext: %s.", GetTilingContextDebugStr().c_str());

    OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(opName, "invalid context."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeLayout(),
                OP_LOGE_WITHOUT_REPORT(opName, "fail to analyze context info."), return ge::GRAPH_FAILED);
    // 将基本输入参数传给tilingdata
    sliGradkllossBaseParams_->set_bSize(bSize);
    sliGradkllossBaseParams_->set_n2Size(n2Size);
    sliGradkllossBaseParams_->set_gSizeQuery(gSizeQuery);
    sliGradkllossBaseParams_->set_gSizeQueryIndex(gSizeQueryIndex);
    sliGradkllossBaseParams_->set_s1Size(s1Size);
    sliGradkllossBaseParams_->set_s2Size(s2Size);
    sliGradkllossBaseParams_->set_dSizeQuery(dSizeQuery);
    sliGradkllossBaseParams_->set_dSizeQueryIndex(dSizeQueryIndex);
    sliGradkllossBaseParams_->set_kSize(kSize);
    sliGradkllossBaseParams_->set_sparseMode(sparseMode);
    sliGradkllossBaseParams_->set_scaleValue(scaleValue);

    OP_LOGW(context_,
            "INPUTPARAM bsize:[%d], n2Size:[%d], gSizeQuery:[%d], dSizeQueryIndex:[%d], s1Size:[%d], s2Size:[%d], "
            "dSizeQuery:[%d], dSizeQueryIndex:[%d], kSize:[%d], sparseMode:[%d], scaleValue:[%f] .",
            bSize, n2Size, gSizeQuery, gSizeQueryIndex, s1Size, s2Size, dSizeQuery, dSizeQueryIndex, kSize, sparseMode,
            scaleValue);
    return ge::GRAPH_SUCCESS;
}

int64_t SparseLightningIndexerGradKLLossTilingBaseRegbase::GetS2RealSize(int32_t sparseMode, int32_t s1Size,
                                                                         int32_t s2Size, int32_t s1Idx)
{
    int64_t s2RealSize = 0;
    // sparsemode = 3 的情形
    if (sparseMode == static_cast<int32_t>(slig::SparseMode::RIGHT_DOWN_CAUSAL)) {
        s2RealSize = static_cast<int64_t>((s2Size - s1Size) + s1Idx + 1);
        if (s2RealSize <= 0) {
            s2RealSize = static_cast<int64_t>(s2Size);
        }
    }
    s2RealSize = AlignUp(s2RealSize, 128L);
    return std::min(s2RealSize, (int64_t)sliGradkllossBaseParams_->get_kSize());
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::InitSparseValidArray(std::vector<int64_t>& sparseValidArray)
{
    OP_CHECK_IF(sparseValidArray.size() == 0,
                OPS_REPORT_VECTOR_INNER_ERR(opName, "Sparse valid array size should be larger than 0."), return false);

    uint32_t sparseMode = sliGradkllossBaseParams_->get_sparseMode();
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        int64_t totalSize = 0;
        int64_t accumS1 = 0;
        for (int32_t i = 0; i < bSize; i++) {
            int64_t s1Size = actualSeqLenData[i];
            int64_t s2Size = actualSeqLenKData[i];
            for (int64_t j = 0; j < s1Size; j++) {
                int64_t s2RealSize = GetS2RealSize(sparseMode, s1Size, s2Size, j);
                sparseValidArray[accumS1] = s2RealSize;
                accumS1++;
            }
        }
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        int64_t accum = 0;
        for (int32_t i = 0; i < bSize; i++) {
            for (int64_t j = 0; j < s1Size; j++) {
                int64_t s2RealSize = GetS2RealSize(sparseMode, s1Size, s2Size, j);
                sparseValidArray[accum] = s2RealSize;
                accum++;
            }
        }
    }

    return true;
}

inline bool SparseLightningIndexerGradKLLossTilingBaseRegbase::InitLoadValue(
    const std::vector<int64_t>& sparseValidArray, int64_t validAicNum, int64_t totalSize,
    const std::vector<int64_t>& sparseStartIdx, std::vector<int64_t>& localValue)
{
    for (int64_t idx = 0; idx < validAicNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        int64_t end = ((idx + 1) < validAicNum) ? sparseStartIdx[idx + 1] : totalSize;
        if (start < totalSize) {
            localValue[idx] = std::accumulate(sparseValidArray.begin() + start, sparseValidArray.begin() + end, 0LL);
        } else {
            break;
        }
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::BalanceLoad(const std::vector<int64_t>& sparseValidArray,
                                                                    std::vector<int64_t>& localValue,
                                                                    std::vector<int64_t>& sparseStartIdx)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum =
        std::min(static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum()), static_cast<int64_t>(aicNum));
    int64_t totalSize = sliGradkllossMultiCoreParams_->get_totalSize();
    int64_t maxVal = *std::max_element(localValue.begin(), localValue.end());
    int64_t tmpMaxVal = maxVal;

    // 从前往后遍历
    for (int64_t idx = 1; idx < validAicNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        if (start < totalSize && start > 0 && ((localValue[idx - 1] + sparseValidArray[start]) < maxVal)) {
            localValue[idx - 1] += sparseValidArray[start];
            localValue[idx] -= sparseValidArray[start];
            sparseStartIdx[idx] += 1;
        } else if (start == totalSize) {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    // 从后往前遍历
    for (int64_t idx = validAicNum - 1; idx > 0; --idx) {
        int64_t start = sparseStartIdx[idx];
        if (start == totalSize) {
            if (sparseStartIdx[idx - 1] == totalSize) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] = sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else if (start > 0) {
            if ((localValue[idx] + sparseValidArray[start - 1]) >= tmpMaxVal) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] += sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    return (tmpMaxVal >= maxVal) ? false : true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::Balance4DLoad(std::vector<int64_t>& tmpSparseValue,
                                                                      const std::vector<int64_t> sparseValidArray,
                                                                      const int64_t balanceNum)
{
    int64_t tmpIndex = 0;
    tmpSparseValue[tmpIndex] = 0;
    int64_t sumTmpArray = 0;
    int64_t sumTmpArrayLast = 0; // 记录上次的总和值
    for (int64_t idx = 0; idx < sparseValidArray.size(); ++idx) {
        // 第一次分到最后一块后就没必须计算，剩余的直接分给最后一个核即可
        if (tmpIndex == static_cast<int64_t>(tmpSparseValue.size()) - 1) {
            break;
        }

        sumTmpArrayLast = sumTmpArray;
        sumTmpArray += sparseValidArray[idx];
        if (sumTmpArray == balanceNum) {
            tmpIndex = (tmpIndex + 1 < tmpSparseValue.size()) ? tmpIndex + 1 : tmpSparseValue.size() - 1;
            tmpSparseValue[tmpIndex] = idx + 1; // 刚好等于均值时核的末尾为idx
            sumTmpArray = 0;                    // 重新计算总和
        } else if (sumTmpArray > balanceNum) {
            tmpIndex = (tmpIndex + 1 < tmpSparseValue.size()) ? tmpIndex + 1 : tmpSparseValue.size() - 1;
            // 第一次总和大于均值，判断前面一次和当前哪个更接近均值
            if (balanceNum - sumTmpArrayLast >= sumTmpArray - balanceNum) {
                // 当前更接近，取当前值
                tmpSparseValue[tmpIndex] = idx + 1; // 刚好等于均值时核的末尾为idx
            } else {
                // 上一次更接近， 取上一次值
                tmpSparseValue[tmpIndex] = idx; // 刚好等于均值时核的末尾为idx
                idx--; // 记录的上一个值，重新计算时也需要从上一个值开始计算
            }
            sumTmpArray = 0; // 重新计算总和
        }
    }
    return true;
}

// 负载均衡
bool SparseLightningIndexerGradKLLossTilingBaseRegbase::SetSparseStartIdx(const std::vector<int64_t>& sparseValidArray,
                                                                          int64_t maxCoreNum)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum = static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum());
    int64_t totalSize = sliGradkllossMultiCoreParams_->get_totalSize();
    int64_t* sparseStartIdx = sliGradkllossMultiCoreParams_->get_bS1Ptr();
    int64_t splitFactorSize = sliGradkllossMultiCoreParams_->get_splitFactorSize();

    OP_CHECK_IF(totalSize <= 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "totalSize should be larger than 0."),
                return false);
    // initLoad: 使用均分策略, 保证后续不会比均分差
    std::vector<int64_t> localSparseStartIdx(aicNum, totalSize);
    for (int64_t idx = 0; idx < static_cast<int64_t>(aicNum); ++idx) {
        localSparseStartIdx[idx] = std::min((idx * splitFactorSize), totalSize);
    }
    std::vector<int64_t> localValue(validAicNum, 0);
    // 得到了每个核需要计算的S2数量，在T方向平均分配，但是有于有Sparse的存在，localValue中的数值，每个核之间应该差距很大
    InitLoadValue(sparseValidArray, validAicNum, totalSize, localSparseStartIdx, localValue);

    // 负载均衡粗调
    std::vector<int64_t> tmpLocalValue(validAicNum, 0);
    std::vector<int64_t> tmpsparseStartIdx(aicNum, totalSize);
    int64_t sparseArraySum =
        std::accumulate(sparseValidArray.begin(), sparseValidArray.end(), 0LL); // 得到所有T上的S2的总数量
    int64_t avgVal = CeilDivision(sparseArraySum, validAicNum); // 平均每个核需要处理的S2的总数量

    tmpsparseStartIdx[0] = 0;
    for (int64_t idx = 1; idx < static_cast<int64_t>(aicNum); ++idx) {
        int64_t start = tmpsparseStartIdx[idx - 1];
        int64_t singleLoadValue = 0;
        tmpsparseStartIdx[idx] = start;
        while (singleLoadValue < avgVal && tmpsparseStartIdx[idx] < totalSize) {
            singleLoadValue += sparseValidArray[tmpsparseStartIdx[idx]];
            tmpsparseStartIdx[idx] += 1;
        }

        if ((start + 1) < tmpsparseStartIdx[idx]) {
            int64_t redoSingleLoadValue = singleLoadValue - sparseValidArray[tmpsparseStartIdx[idx] - 1];
            tmpsparseStartIdx[idx] = ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) ?
                                         (tmpsparseStartIdx[idx] - 1) :
                                         (tmpsparseStartIdx[idx]);
            singleLoadValue =
                ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) ? redoSingleLoadValue : singleLoadValue;
            sparseArraySum -= singleLoadValue;
            avgVal = CeilDivision(sparseArraySum, (validAicNum - idx));
        }
    }

    InitLoadValue(sparseValidArray, validAicNum, totalSize, tmpsparseStartIdx, tmpLocalValue);

    // 负载均衡精调
    while (BalanceLoad(sparseValidArray, tmpLocalValue, tmpsparseStartIdx)) {
        // 根据负载均衡是否能得到更好预测结果决定是否结束循环
    }

    // exchange initLoad and 负载均衡
    if ((*std::max_element(localValue.begin(), localValue.end())) >
        (*std::max_element(tmpLocalValue.begin(), tmpLocalValue.end()))) {
        localSparseStartIdx.swap(tmpsparseStartIdx);
        localValue.swap(tmpLocalValue);
    }
    for (int64_t idx = 0; idx < static_cast<int64_t>(aicNum); ++idx) {
        sparseStartIdx[idx] = localSparseStartIdx[idx];
    }

    for (int64_t idx = 1; idx < static_cast<int64_t>(MAX_CORE_NUM_REGBASE); ++idx) {
        if (sparseStartIdx[idx] == 0) {
            sparseStartIdx[idx] = static_cast<int64_t>(sparseValidArray.size()); // 赋值为s1最大值
        }
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::SetSparseParamsRegbase(int64_t maxCoreNum)
{
    const int64_t totalSize = sliGradkllossMultiCoreParams_->get_totalSize();
    try {
        std::vector<int64_t> sparseValidArray(totalSize, 0);
        return InitSparseValidArray(sparseValidArray) && SetSparseStartIdx(sparseValidArray, maxCoreNum);
    } catch (const std::length_error&) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            opName, "query", Ops::Base::ToString(context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape()).c_str(),
            InputErrorReason("The %ld active query tokens exceed the host scheduling container capacity", totalSize)
                .c_str());
    } catch (const std::bad_alloc&) {
        const auto reason = InputErrorReason(
            "Cannot allocate host scheduling storage for %ld active query tokens; reduce the query sequence size",
            totalSize);
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{opName, reason.c_str()}));
    }
    return false;
}

// 计算S1的总个数
int64_t SparseLightningIndexerGradKLLossTilingBaseRegbase::CalcTotalSize()
{
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return realT1Size;
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        return static_cast<int64_t>(bSize) * s1Size;
    }
    return 0; // 什么也不走就返回0
}

void SparseLightningIndexerGradKLLossTilingBaseRegbase::SetMultiCoreParamsRegbase(int64_t totalSize, int64_t coreNum,
                                                                                  uint32_t syKTotalSize,
                                                                                  uint32_t pKTotalSize)
{
    int64_t actualUsedCoreNum = deterministic ? coreNum : std::min(totalSize, static_cast<int64_t>(coreNum));
    sliGradkllossMultiCoreParams_->set_coreNum(static_cast<int32_t>(actualUsedCoreNum));
    sliGradkllossMultiCoreParams_->set_totalSize(totalSize);
    sliGradkllossMultiCoreParams_->set_splitFactorSize(CeilDivision(totalSize, actualUsedCoreNum));
    sliGradkllossMultiCoreParams_->set_syKTotalSize(syKTotalSize);
    sliGradkllossMultiCoreParams_->set_pKTotalSize(pKTotalSize);
}

bool SparseLightningIndexerGradKLLossTilingBaseRegbase::InitOutputSplit()
{
    SLIGradKLLossInitOutputParamsRegbase* initoutput = &tilingData->initOutputParams;
    auto& dKeyIndexShape = context_->GetOutputShape(1)->GetStorageShape();
    int64_t totalKeyTokens = 0;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        totalKeyTokens = dKeyIndexShape.GetDim(0);
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        totalKeyTokens = static_cast<int64_t>(bSize) * dKeyIndexShape.GetDim(1);
    }
    OP_CHECK_IF(
        totalKeyTokens > std::numeric_limits<int64_t>::max() / dSizeQueryIndex,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "d_key_index", Ops::Base::ToString(dKeyIndexShape).c_str(),
                                              "The total output element count must fit INT64"),
        return false);
    const int64_t totalsize = totalKeyTokens * dSizeQueryIndex;
    // 单个核均分元素数量
    const int64_t perCoreSize = CeilDiv(totalsize, static_cast<int64_t>(aivNum));
    OP_CHECK_IF(
        perCoreSize > std::numeric_limits<uint32_t>::max(),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            opName, "d_key_index", Ops::Base::ToString(dKeyIndexShape).c_str(),
            InputErrorReason("Output initialization requires %ld elements per vector core; the limit is UINT32_MAX",
                             perCoreSize)
                .c_str()),
        return false);
    const uint32_t singlecoresize = static_cast<uint32_t>(perCoreSize);
    // 实际使用的AIV核数 = 实际使用的AIC核数 * 单个AIC配对的AIV核数（由平台核数比推导，适配950/950PR等不同型号）
    int32_t perAicAivNum = aicNum > 0 ? static_cast<int32_t>(aivNum / aicNum) : 1;
    int32_t actualAivNum = static_cast<int32_t>(sliGradkllossMultiCoreParams_->get_coreNum()) * perAicAivNum;
    sliGradkllossBaseParams_->set_totalAivNum(actualAivNum);
    OP_LOGD(context_, "init output split: aiv[%u] outputSize[%ld] perCore[%u]", aivNum, totalsize, singlecoresize);
    initoutput->set_singleCoreSize(singlecoresize);
    initoutput->set_totalOutputSize(totalsize);
    return true;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::DoOpTiling()
{
    OP_LOGD(context_, "try template[%s]", templateName);
    // 无多余操作，分核，目前只实现TND场景分核
    int64_t totalSize = CalcTotalSize();
    uint32_t syKTotalSize = gSizeQueryIndex == NQUERYINDEX_SIZE_24 ? 12288 : 16384;
    uint32_t pKTotalSize = gSizeQuery == NQUERY_SIZE_48 ? 12288 : 16384;
    SetMultiCoreParamsRegbase(totalSize, static_cast<int64_t>(aicNum), syKTotalSize, pKTotalSize);
    context_->SetBlockDim(sliGradkllossMultiCoreParams_->get_coreNum()); // 使用的核数确定
    context_->SetScheduleMode(1);
    if (!InitOutputSplit()) { // Validate the output size before allocating the host scheduling arrays.
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> shapeVec = {1, kSize};
    ge::Shape srcShape(shapeVec);
    int64_t softmaxTmpBufferSize = BUFFER_SIZE_BYTE_32K; // 需要32KB
    if (kSize > BUFFER_SIZE_BYTE_2K) {
        softmaxTmpBufferSize = BUFFER_SIZE_BYTE_33K; // kSize >2048 需要33kB
    }
    SoftMaxTilingFunc(srcShape, 4, softmaxTmpBufferSize, tilingData->vectorParams.softmaxYTilingData);

    if (!SetSparseParamsRegbase(static_cast<int64_t>(aicNum))) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_, "ending template[%s]", templateName);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t SparseLightningIndexerGradKLLossTilingBaseRegbase::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint8_t>(hasRope), static_cast<uint8_t>(topKRange),
                              static_cast<uint8_t>(tilingKeyLayout), static_cast<uint8_t>(tilingKeyLayout),
                              static_cast<uint8_t>(sparseMode), static_cast<uint8_t>(deterministic),
                              static_cast<uint8_t>(hasSink));
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseRegbase::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    int64_t reduceSumOffset = kSize * sizeof(float);
    int64_t reluOffset = gSizeQueryIndex * kSize * sizeof(float);
    int64_t gatherSYOffset = kSize * dSizeQueryIndex * 2; // 2代表输入D类型大小
    int64_t scatterAddOutSize;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        scatterAddOutSize = accumS2 * dSizeQueryIndex * sizeof(float); // batch
    } else {
        scatterAddOutSize = static_cast<int64_t>(bSize) * s2Size * dSizeQueryIndex * sizeof(float); // batch
    }
    int64_t lossSize = sizeof(float) * SIZE_128;                                  // 为了512Byte对齐
    int64_t bmm3Size = kSize * dSizeQueryIndex * sizeof(float) * PING_PONG_VALUE; // 确定性计算场景开pingpong

    int64_t usedCoreNum = static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum());
    int64_t singlecoreTotalSize = PING_PONG_VALUE * reduceSumOffset + reluOffset + gatherSYOffset;
    if (hasSink) {
        singlecoreTotalSize += 2 * sizeof(float); // psinkSync: one float per subBlock
    }
    int64_t multicoreTotalsize = 0;
    if (deterministic) {
        multicoreTotalsize =
            singlecoreTotalSize * usedCoreNum + scatterAddOutSize * 2 + lossSize + bmm3Size * usedCoreNum;
    } else {
        multicoreTotalsize = singlecoreTotalSize * usedCoreNum + scatterAddOutSize;
    }
    workspaces[0] = static_cast<size_t>(multicoreTotalsize) + WORK_SPACE_RESERVE_SIZE; // 预留16M空间必须加;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(SparseLightningIndexerGradKLLoss, SparseLightningIndexerGradKLLossTilingBaseRegbase,
                                   static_cast<int32_t>(Ops::Base::DAV_3510), 1);
} // namespace optiling
