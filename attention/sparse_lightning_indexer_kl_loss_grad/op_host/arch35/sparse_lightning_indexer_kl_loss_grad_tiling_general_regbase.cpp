/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/* !
 * \file sparse_lightning_indexer_kl_loss_grad_tiling_general_regbase.cpp
 * \brief
 */

#include "sparse_lightning_indexer_kl_loss_grad_tiling_general_regbase.h"
#include "op_host/tiling_templates_registry.h"
#include <tiling/tiling_api.h>
#include <limits>
#include <string>
#include "../../op_kernel/arch35/sparse_lightning_indexer_kl_loss_grad_metadata_arch35.h"

using namespace ge;
using namespace AscendC;

namespace optiling {
static const int64_t PING_PONG_VALUE = 2L;
static const int64_t GM_ALIGN = 512;
static const int32_t FRACTAL_NUM = 16L;
static constexpr size_t WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024;
static constexpr uint32_t B32 = 4; // 4B
static constexpr uint32_t B16 = 2;
static constexpr uint32_t BASE_LEN_256 = 256;

static constexpr size_t SIZE_1 = 1;
static constexpr size_t SIZE_128 = 128;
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

static constexpr uint32_t NQUERY_SIZE_8 = 8;
static constexpr uint32_t NQUERY_SIZE_16 = 16;
static constexpr uint32_t NQUERY_SIZE_32 = 32;
static constexpr uint32_t NQUERY_SIZE_64 = 64;
static constexpr uint32_t NQUERY_SIZE_128 = 128;

static constexpr uint32_t NQUERYINDEX_SIZE_1 = 1;
static constexpr uint32_t NQUERYINDEX_SIZE_8 = 8;
static constexpr uint32_t NQUERYINDEX_SIZE_16 = 16;
static constexpr uint32_t NQUERYINDEX_SIZE_32 = 32;
static constexpr uint32_t NQUERYINDEX_SIZE_64 = 64;

static constexpr uint32_t NKEYINDEX_SIZE_1 = 1;
static constexpr uint32_t D_SIZE_512 = 512;
static constexpr uint32_t DINDEX_SIZE_128 = 128;
static constexpr uint32_t TOPK_SIZE_2048 = 2048;
static constexpr uint32_t CMP_RATIO_1 = 1;
static constexpr uint32_t CMP_RATIO_128 = 128;
static constexpr uint32_t DETER_MODE_0 = 0;
static constexpr uint32_t DETER_MODE_2 = 2;
static constexpr int64_t WINDOWS_INF = -1;
static constexpr int64_t SPARSE_MODE_SIZE_3 = 3;
static constexpr int64_t SPARSE_MODE_SIZE_0 = 0;
static constexpr int64_t SPARSE_COUNT_SIZE_2048 = 2048;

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

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::CheckOutShape(gert::Shape& inputshape,
                                                                                    const char* inputName,
                                                                                    gert::Shape& outputshape)
{
    OP_CHECK_IF(
        inputshape != outputshape,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, inputName, Ops::Base::ToString(std::vector<const gert::Shape*>{&inputshape, &outputshape}).c_str(),
            "The output shape must equal its corresponding input shape"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 比较输出与输入的维度是否对应
ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::CheckOutPut()
{
    const size_t layoutLen = strlen(layoutQuery);
    const char* inputNames[] = {"q", "k", "w", "sparse_indices", "attn_softmax_l1_norm"};
    const size_t expectedRanks[] = {layoutLen, layoutLen, layoutLen - 1, layoutLen, layoutLen};
    for (size_t index = 0; index < 5; ++index) {
        const auto& shape = context_->GetInputShape(index)->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != expectedRanks[index],
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName, inputNames[index], std::to_string(shape.GetDimNum()).c_str(),
                                                 std::to_string(expectedRanks[index]).c_str()),
                    return ge::GRAPH_FAILED);
        for (size_t dim = 0; dim < shape.GetDimNum(); ++dim) {
            const int64_t dimSize = shape.GetDim(dim);
            OP_CHECK_IF(
                dimSize <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, inputNames[index], Ops::Base::ToString(shape).c_str(),
                                                      "Dimensions must be positive"),
                return ge::GRAPH_FAILED);
        }
    }
    const size_t outputInputIndices[] = {0, 1, 2, 4};
    const char* outputNames[] = {"dq", "dk", "dw", "softmax_out"};
    for (size_t index = 0; index < 4; ++index) {
        const auto& inputShape = context_->GetInputShape(outputInputIndices[index])->GetStorageShape();
        const auto& outputShape = context_->GetOutputShape(index)->GetStorageShape();
        OP_CHECK_IF(inputShape != outputShape,
                    OP_LOGE_FOR_INVALID_SHAPE(opName, outputNames[index], Ops::Base::ToString(outputShape).c_str(),
                                              Ops::Base::ToString(inputShape).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::CheckContext()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attributes"), return ge::GRAPH_FAILED);
    size_t idx = 0;
    // 输入属性参数验证
    auto layoutQueryPtr = attrs->GetAttrPointer<char>(idx++);
    auto layoutKeyPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    auto cmpRatioPtr = attrs->GetAttrPointer<int64_t>(idx++);
    size_t* workspaces = context_->GetWorkspaceSizes(1);

    OP_CHECK_IF(layoutQueryPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "layout_q"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(layoutKeyPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "layout_k"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "mask_mode"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(cmpRatioPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "cmp_ratio"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);

    // 输入shape验证
    auto queryIndexShape = context_->GetInputShape(QUERY_INPUT_INDEX);
    auto keyIndexShape = context_->GetInputShape(KEY_INPUT_INDEX);
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX);
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX);
    auto attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX);
    // 可选输入shape验证
    auto metadataShape = context_->GetOptionalInputShape(METADATA_INPUT_INDEX);
    // 输出shape验证
    auto dQueryIndexShape = context_->GetOutputShape(D_QUERY_OUTPUT_INDEX);
    auto dKeyIndexShape = context_->GetOutputShape(D_KEY_OUTPUT_INDEX);
    auto dWeightsShape = context_->GetOutputShape(D_WEIGHTS_OUTPUT_INDEX);
    auto softmaxOutShape = context_->GetOutputShape(SOFTMAX_OUT_OUTPUT_INDEX);

    OP_CHECK_IF(queryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "q"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "k"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "w"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseIndicesShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_indices"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(attnSoftmaxL1Shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attn_softmax_l1_norm"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dQueryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dq"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dKeyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dk"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dWeightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dw"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_out"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());

    const auto& metadata = metadataShape->GetStorageShape();
    OP_CHECK_IF(metadata.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "metadata", std::to_string(metadata.GetDimNum()).c_str(), "1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadata.GetDim(0) != static_cast<int64_t>(SLIKG_METADATA_SIZE),
                OP_LOGE_FOR_INVALID_SHAPE(opName, "metadata", Ops::Base::ToString(metadata).c_str(),
                                          ("[" + std::to_string(SLIKG_METADATA_SIZE) + "]").c_str()),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    size_t idx = 0;
    auto layoutQueryPtr = attrs->GetAttrPointer<char>(idx++);
    auto layoutKeyPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    auto cmpRatioPtr = attrs->GetAttrPointer<int64_t>(idx++);
    auto cmpResidualK = context_->GetOptionalInputShape(CMP_RESIDUAL_KEY_INPUT_INDEX);
    layoutQuery = layoutQueryPtr;
    layoutKey = layoutKeyPtr;
    const int64_t sparseModeValue = *sparseModePtr;
    const int64_t cmpRatioValue = *cmpRatioPtr;
    deterministic = (context_->GetDeterministic() == 1);
    OP_CHECK_IF(strcmp(layoutQuery, "TND") != 0 && strcmp(layoutQuery, "BSND") != 0,
                OP_LOGE_FOR_INVALID_FORMAT(opName, "layout_q", layoutQuery, "TND or BSND"), return false);
    OP_CHECK_IF(strcmp(layoutKey, "TND") != 0 && strcmp(layoutKey, "BSND") != 0,
                OP_LOGE_FOR_INVALID_FORMAT(opName, "layout_k", layoutKey, "TND or BSND"), return false);
    OP_CHECK_IF(strcmp(layoutQuery, layoutKey) != 0,
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, "layout_q, layout_k",
                                                        (std::string(layoutQuery) + ", " + layoutKey).c_str(),
                                                        "Query and key layouts must be identical"),
                return false);
    OP_CHECK_IF((sparseModeValue != SPARSE_MODE_SIZE_3 && sparseModeValue != SPARSE_MODE_SIZE_0),
                OP_LOGE_FOR_INVALID_VALUE(opName, "mask_mode", std::to_string(sparseModeValue).c_str(), "0 or 3"),
                return false);
    OP_CHECK_IF((cmpRatioValue < CMP_RATIO_1 || cmpRatioValue > CMP_RATIO_128),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "cmp_ratio", std::to_string(cmpRatioValue).c_str(),
                                                      "cmp_ratio must be in [1, 128]"),
                return false);
    OP_CHECK_IF((sparseModeValue == SPARSE_MODE_SIZE_3 && cmpRatioValue != 1 && cmpResidualK == nullptr),
                OP_LOGE_WITH_INVALID_INPUT(opName, "cmp_residual_k"), return false);

    OP_CHECK_IF(
        strcmp(layoutQuery, "TND") == 0 && context_->GetOptionalInputTensor(CU_SEQLENS_QUERY_INPUT_INDEX) == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens_q"), return false);
    OP_CHECK_IF(
        strcmp(layoutKey, "TND") == 0 && context_->GetOptionalInputTensor(CU_SEQLENS_KEY_INPUT_INDEX) == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens_k"), return false);

    sparseMode = sparseModeValue;
    cmpRatio = cmpRatioValue;
    OP_LOGD(context_, "attrs: layout_query[%s] layout_key[%s] sparse_mode[%d] cmp_ratio[%d].", layoutQuery, layoutKey,
            sparseMode, cmpRatio);

    if (CheckOutPut() == ge::GRAPH_FAILED) {
        return false;
    }
    return true;
}

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeDimLayout(const gert::Shape& queryIndexShape,
                                                                            const gert::Shape& keyIndexShape,
                                                                            const gert::Shape& weightsShape,
                                                                            const gert::Shape& topKShape,
                                                                            size_t layoutLen)
{
    if (layoutLen == 3UL) {
        if (layoutQuery[0] == 'T' && layoutQuery[1] == 'N' && layoutQuery[2] == 'D') {
            const int64_t t1Dim = queryIndexShape.GetDim(0);
            const int64_t t2Dim = keyIndexShape.GetDim(0);
            OP_CHECK_IF(t1Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The T1 dimension must fit INT32"),
                        return false);
            OP_CHECK_IF(t2Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                              "The T2 dimension must fit INT32"),
                        return false);
            t1Size = static_cast<int32_t>(t1Dim); // TND只有三个数值 T:0 N:1 D:2
            t2Size = static_cast<int32_t>(t2Dim);
            realT1Size = t1Dim;
            const gert::Shape& actSeqQLenShape =
                context_->GetOptionalInputTensor(CU_SEQLENS_QUERY_INPUT_INDEX)->GetStorageShape();
            OP_CHECK_IF(actSeqQLenShape.GetDimNum() != 1,
                        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "cu_seqlens_q",
                                                     std::to_string(actSeqQLenShape.GetDimNum()).c_str(), "1"),
                        return false);
            OP_CHECK_IF(
                actSeqQLenShape.GetDim(0) < 2 || actSeqQLenShape.GetDim(0) - 1 > std::numeric_limits<int32_t>::max(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "cu_seqlens_q",
                                                      Ops::Base::ToString(actSeqQLenShape).c_str(),
                                                      "TND requires B + 1 elements with B > 0 and B <= INT32_MAX"),
                return false);
            bSize = static_cast<int32_t>(actSeqQLenShape.GetDim(0) - 1);
            s1Size = t1Size;
            s2Size = t2Size;
            accumS2 = t2Dim;
            n1Size = queryIndexShape.GetDim(1);
            n2Size = keyIndexShape.GetDim(1);
            OP_CHECK_IF(n1Size < 1 || n1Size > 128,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The query head count must be in [1, 128]"),
                        return false);
            OP_CHECK_IF(n2Size != 1,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                              "The key head count must be 1"),
                        return false);
            gSizeQuery = queryIndexShape.GetDim(1) / n2Size;
            gSizeQueryIndex = queryIndexShape.GetDim(1) / n2Size;
            dSizeQuery = queryIndexShape.GetDim(2);
            dSizeQueryIndex = queryIndexShape.GetDim(2);
            OP_CHECK_IF(dSizeQueryIndex != 128,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The head dimension must be 128"),
                        return false);
            kSize = topKShape.GetDim(2);
            OP_CHECK_IF(
                kSize < 1 || kSize > BUFFER_SIZE_BYTE_2K,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "The last dimension K must be in [1, 2048]"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_TND;
        }
    } else if (layoutLen == 4UL) {
        if (layoutQuery[0] == 'B' && layoutQuery[1] == 'S' && layoutQuery[2] == 'N' && layoutQuery[3] == 'D') {
            const int64_t bDim = queryIndexShape.GetDim(0);
            const int64_t s1Dim = queryIndexShape.GetDim(1);
            const int64_t s2Dim = keyIndexShape.GetDim(1);
            OP_CHECK_IF(bDim < SIZE_1 || bDim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The batch size must be in [1, INT32_MAX]"),
                        return false);
            OP_CHECK_IF(s1Dim < SIZE_1 || s1Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The query sequence length must be in [1, INT32_MAX]"),
                        return false);
            OP_CHECK_IF(s2Dim < SIZE_1 || s2Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                              "The key sequence length must be in [1, INT32_MAX]"),
                        return false);
            bSize = static_cast<int32_t>(bDim);
            s1Size = static_cast<int32_t>(s1Dim);
            s2Size = static_cast<int32_t>(s2Dim);
            n1Size = queryIndexShape.GetDim(2);
            n2Size = keyIndexShape.GetDim(2);
            OP_CHECK_IF(n1Size < 1 || n1Size > 128,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The query head count must be in [1, 128]"),
                        return false);
            OP_CHECK_IF(n2Size != 1,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                              "The key head count must be 1"),
                        return false);
            gSizeQueryIndex = queryIndexShape.GetDim(2) / n2Size;
            dSizeQueryIndex = queryIndexShape.GetDim(3);
            OP_CHECK_IF(dSizeQueryIndex != 128,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The head dimension must be 128"),
                        return false);
            kSize = topKShape.GetDim(3);
            OP_CHECK_IF(
                kSize < 1 || kSize > BUFFER_SIZE_BYTE_2K,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "The last dimension K must be in [1, 2048]"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_BSND;
        }
    } else {
        return false;
    }

    return true;
}

// 对每一个输入参数的变量类型进行对比校验
bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeDtype()
{
    auto queryDesc = context_->GetInputDesc(QUERY_INPUT_INDEX);
    auto keyDesc = context_->GetInputDesc(KEY_INPUT_INDEX);
    OP_CHECK_IF(queryDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "q"), return false);
    OP_CHECK_IF(keyDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "k"), return false);
    const auto queryDtype = queryDesc->GetDataType();
    const auto keyDtype = keyDesc->GetDataType();
    OP_CHECK_IF(queryDtype != ge::DT_FLOAT16 && queryDtype != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE(opName, "q", ge::TypeUtils::DataTypeToSerialString(queryDtype).c_str(),
                                          "FLOAT16 or BF16"),
                return false);
    OP_CHECK_IF(queryDtype != keyDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "q, k",
                                                       (ge::TypeUtils::DataTypeToSerialString(queryDtype) + ", " +
                                                        ge::TypeUtils::DataTypeToSerialString(keyDtype))
                                                           .c_str(),
                                                       "q and k must have the same dtype"),
                return false);
    struct InputDtypeRule {
        uint32_t index;
        const char* name;
        ge::DataType dtype;
    };
    const InputDtypeRule rules[] = {{WEIGHT_INPUT_INDEX, "w", ge::DT_FLOAT},
                                    {ATTN_SOFTMAX_L1_NORM_INPUT_INDEX, "attn_softmax_l1_norm", ge::DT_FLOAT},
                                    {SPARSE_INDICES_INPUT_INDEX, "sparse_indices", ge::DT_INT32}};
    for (const auto& rule : rules) {
        const auto* desc = context_->GetInputDesc(rule.index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, rule.name), return false);
        OP_CHECK_IF(desc->GetDataType() != rule.dtype,
                    OP_LOGE_FOR_INVALID_DTYPE(opName, rule.name,
                                              ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                              ge::TypeUtils::DataTypeToSerialString(rule.dtype).c_str()),
                    return false);
    }
    const InputDtypeRule optionalRules[] = {
        {CU_SEQLENS_QUERY_INPUT_INDEX, "cu_seqlens_q", ge::DT_INT32},
        {CU_SEQLENS_KEY_INPUT_INDEX, "cu_seqlens_k", ge::DT_INT32},
        {SEQUSED_QUERY_INPUT_INDEX, "seqused_q", ge::DT_INT32},
        {SEQUSED_KEY_INPUT_INDEX, "seqused_k", ge::DT_INT32},
        {CMP_RESIDUAL_KEY_INPUT_INDEX, "cmp_residual_k", ge::DT_INT32},
        {METADATA_INPUT_INDEX, "metadata", ge::DT_INT32},
    };
    for (const auto& rule : optionalRules) {
        if (context_->GetOptionalInputTensor(rule.index) == nullptr) {
            continue;
        }
        const auto* desc = context_->GetOptionalInputDesc(rule.index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, rule.name), return false);
        OP_CHECK_IF(desc->GetDataType() != rule.dtype,
                    OP_LOGE_FOR_INVALID_DTYPE(
                        opName, rule.name, ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(), "INT32"),
                    return false);
    }
    return true;
}

// 输入shape进行交叉验证，防止数据错误输入
bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::CrossShapeVerify()
{
    auto queryIndexShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto keyIndexShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();
    auto attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX)->GetStorageShape();
    // 下面数字对应shape输入位置
    if (layoutQuery[0] == 'T' && layoutQuery[1] == 'N' && layoutQuery[2] == 'D') {
        int64_t t1Len = queryIndexShape[0];
        int64_t n1Len = queryIndexShape[1];
        int64_t t2Len = keyIndexShape[0];
        int64_t n2Len = keyIndexShape[1];
        // 验证T1
        OP_CHECK_IF(weightsShape[0] != t1Len || sparseIndicesShape[0] != t1Len || attnSoftmaxL1Shape[0] != t1Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w, sparse_indices, attn_softmax_l1_norm",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape,
                                                                            &sparseIndicesShape, &attnSoftmaxL1Shape})
                            .c_str(),
                        "The T1 dimensions of these inputs must match"),
                    return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(queryIndexShape[1] < NQUERYINDEX_SIZE_1 || queryIndexShape[1] > NQUERY_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                          "The query head count must be in [1, 128]"),
                    return false);
        // 验证N Index
        OP_CHECK_IF(queryIndexShape[1] != weightsShape[1],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape}).c_str(),
                        "The head count of w must equal the query head count"),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyIndexShape[1] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        OP_CHECK_IF(sparseIndicesShape[1] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices",
                                                          Ops::Base::ToString(sparseIndicesShape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        OP_CHECK_IF(attnSoftmaxL1Shape[1] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                          Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        // 验证N2
        OP_CHECK_IF(sparseIndicesShape[1] != keyIndexShape[1] || attnSoftmaxL1Shape[1] != keyIndexShape[1],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "k, sparse_indices, attn_softmax_l1_norm",
                        Ops::Base::ToString(
                            std::vector<const gert::Shape*>{&keyIndexShape, &sparseIndicesShape, &attnSoftmaxL1Shape})
                            .c_str(),
                        "The key head dimensions N2 of these inputs must match"),
                    return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryIndexShape[2] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                          "The head dimension D must be 128"),
                    return false);
        OP_CHECK_IF(keyIndexShape[2] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                          "The head dimension D must be 128"),
                    return false);
        // 验证D
        OP_CHECK_IF(keyIndexShape[2] != queryIndexShape[2],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, k",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape}).c_str(),
                        "The query and key head dimensions D must match"),
                    return false);
        // 验证K
        OP_CHECK_IF(
            sparseIndicesShape[2] != attnSoftmaxL1Shape[2],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "sparse_indices, attn_softmax_l1_norm",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&sparseIndicesShape, &attnSoftmaxL1Shape}).c_str(),
                "The last dimensions K of sparse_indices and attn_softmax_l1_norm must match"),
            return false);
    } else if (layoutQuery[0] == 'B' && layoutQuery[1] == 'S' && layoutQuery[2] == 'N' && layoutQuery[3] == 'D') {
        int64_t bLen = queryIndexShape[0];
        int64_t s1Len = queryIndexShape[1];
        int64_t n1Len = queryIndexShape[2];
        int64_t s2Len = keyIndexShape[1];
        int64_t n2Len = keyIndexShape[2];

        // 验证B
        OP_CHECK_IF(
            keyIndexShape[0] != bLen || weightsShape[0] != bLen || sparseIndicesShape[0] != bLen ||
                attnSoftmaxL1Shape[0] != bLen,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "q, k, w, sparse_indices, attn_softmax_l1_norm",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape, &weightsShape,
                                                                    &sparseIndicesShape, &attnSoftmaxL1Shape})
                    .c_str(),
                "The batch dimensions of these inputs must match"),
            return false);
        // 验证s1
        OP_CHECK_IF(weightsShape[1] != s1Len || sparseIndicesShape[1] != s1Len || attnSoftmaxL1Shape[1] != s1Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w, sparse_indices, attn_softmax_l1_norm",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape,
                                                                            &sparseIndicesShape, &attnSoftmaxL1Shape})
                            .c_str(),
                        "The query sequence dimensions of these inputs must match"),
                    return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(n1Len < NQUERYINDEX_SIZE_1 || n1Len > NQUERY_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                          "The query head count must be in [1, 128]"),
                    return false);
        // 验证N Index
        OP_CHECK_IF(weightsShape[2] != n1Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape}).c_str(),
                        "The head count of w must equal the query head count"),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyIndexShape[2] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        OP_CHECK_IF(sparseIndicesShape[2] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices",
                                                          Ops::Base::ToString(sparseIndicesShape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        OP_CHECK_IF(attnSoftmaxL1Shape[2] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                          Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        // 验证N2
        OP_CHECK_IF(sparseIndicesShape[2] != n2Len || attnSoftmaxL1Shape[2] != n2Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "k, sparse_indices, attn_softmax_l1_norm",
                        Ops::Base::ToString(
                            std::vector<const gert::Shape*>{&keyIndexShape, &sparseIndicesShape, &attnSoftmaxL1Shape})
                            .c_str(),
                        "The key head dimensions N2 of these inputs must match"),
                    return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryIndexShape[3] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                          "The head dimension D must be 128"),
                    return false);
        OP_CHECK_IF(keyIndexShape[3] != DINDEX_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                          "The head dimension D must be 128"),
                    return false);
        // 验证D
        OP_CHECK_IF(keyIndexShape[3] != queryIndexShape[3],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, k",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape}).c_str(),
                        "The query and key head dimensions D must match"),
                    return false);
        // 验证K
        OP_CHECK_IF(
            sparseIndicesShape[3] != attnSoftmaxL1Shape[3],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "sparse_indices, attn_softmax_l1_norm",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&sparseIndicesShape, &attnSoftmaxL1Shape}).c_str(),
                "The last dimensions K of sparse_indices and attn_softmax_l1_norm must match"),
            return false);
    }
    return true;
}

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeLayout()
{
    auto& queryIndexShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto& keyIndexShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto& weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto& topKShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();
    auto& attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX)->GetStorageShape();

    size_t layoutLen = strlen(layoutQuery);
    OP_CHECK_IF(!CrossShapeVerify(), OP_LOGE_WITHOUT_REPORT(opName, "CrossShapeVerify Failed"), return false);
    OP_CHECK_IF(!AnalyzeDimLayout(queryIndexShape, keyIndexShape, weightsShape, topKShape, layoutLen),
                OP_LOGE_WITHOUT_REPORT(opName, "Layout %s data analyze failed.", layoutQuery), return false);
    OP_CHECK_IF(gSizeQueryIndex == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                      "The query head count must be positive"),
                return false);
    OP_CHECK_IF(n2Size == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                      "The key head count must be positive"),
                return false);
    OP_CHECK_IF(dSizeQueryIndex <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                      "The query head dimension must be positive"),
                return false);
    return true;
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const SparseLightningIndexerGradCompileInfo*>(context_->GetCompileInfo());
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

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::GetShapeAttrsInfo()
{
    opName = context_->GetNodeName();
    OP_LOGD(opName, "TilingContext: %s.", GetTilingContextDebugStr().c_str());

    OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(opName, "invalid context."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeLayout(),
                OP_LOGE_WITHOUT_REPORT(opName, "fail to analyze context info."), return ge::GRAPH_FAILED);
    // 将基本输入参数传给tilingdata
    sliGradBaseParams_->set_bSize(bSize);
    sliGradBaseParams_->set_t1Size(t1Size);
    sliGradBaseParams_->set_t2Size(t2Size);
    sliGradBaseParams_->set_n2Size(n2Size);
    sliGradBaseParams_->set_gSizeQueryIndex(gSizeQueryIndex);
    sliGradBaseParams_->set_s1Size(s1Size);
    sliGradBaseParams_->set_s2Size(s2Size);
    sliGradBaseParams_->set_dSizeQueryIndex(dSizeQueryIndex);
    sliGradBaseParams_->set_kSize(kSize);
    sliGradBaseParams_->set_sparseMode(sparseMode);
    sliGradBaseParams_->set_cmpRatio(cmpRatio);

    OP_LOGW(context_,
            "INPUTPARAM bsize:[%ld], n2Size:[%ld], gSizeQueryIndex:[%ld],"
            "s1Size:[%ld], s2Size:[%ld], dSizeQueryIndex:[%ld],"
            "kSize:[%ld], sparseMode:[%ld], cmpRatio:[%ld].",
            bSize, n2Size, gSizeQueryIndex, s1Size, s2Size, dSizeQueryIndex, kSize, sparseMode, cmpRatio);

    return ge::GRAPH_SUCCESS;
}

int64_t SparseLightningIndexerKLLossGradTilingGeneralRegbase::GetS2RealSize(int32_t sparseMode, int32_t s1Size,
                                                                            int32_t s2Size, int32_t s1Idx)
{
    int64_t s2RealSize = 0;
    // sparsemode = 3 的情形
    if (sparseMode == static_cast<int32_t>(slikg::SparseMode::RIGHT_DOWN_CAUSAL)) {
        s2RealSize = static_cast<int64_t>((s2Size - s1Size) + s1Idx + 1);
        if (s2RealSize <= 0) {
            s2RealSize = static_cast<int64_t>(s2Size);
        }
    }
    s2RealSize = AlignUp(s2RealSize, 512L);
    return std::min(s2RealSize, (int64_t)sliGradBaseParams_->get_kSize());
}

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::InitSparseValidArray(std::vector<int64_t>& sparseValidArray)
{
    OP_CHECK_IF(sparseValidArray.size() == 0,
                OPS_REPORT_VECTOR_INNER_ERR(opName, "Sparse valid array size should be larger than 0."), return false);

    uint32_t sparseMode = sliGradBaseParams_->get_sparseMode();
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return true;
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

inline bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::InitLoadValue(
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

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::BalanceLoad(const std::vector<int64_t>& sparseValidArray,
                                                                       std::vector<int64_t>& localValue,
                                                                       std::vector<int64_t>& sparseStartIdx)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum =
        std::min(static_cast<int64_t>(sliGradMultiCoreParams_->get_coreNum()), static_cast<int64_t>(aicNum));
    int64_t totalSize = sliGradMultiCoreParams_->get_totalSize();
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

bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::Balance4DLoad(std::vector<int64_t>& tmpSparseValue,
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
bool SparseLightningIndexerKLLossGradTilingGeneralRegbase::SetSparseStartIdx(
    const std::vector<int64_t>& sparseValidArray, int64_t maxCoreNum)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum = static_cast<int64_t>(sliGradMultiCoreParams_->get_coreNum());
    int64_t totalSize = sliGradMultiCoreParams_->get_totalSize();
    int64_t* sparseStartIdx = sliGradMultiCoreParams_->get_bS1Ptr();
    int64_t splitFactorSize = sliGradMultiCoreParams_->get_splitFactorSize();

    OP_CHECK_IF(totalSize <= 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "totalSize should be larger than 0."),
                return false);
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return true;
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        int64_t sparseArraySum =
            std::accumulate(sparseValidArray.begin(), sparseValidArray.end(), 0LL); // 得到所有BS上的S2的总数量
        int64_t balanceNum = CeilDivision(sparseArraySum, validAicNum);
        std::vector<int64_t> tmpSparseValue(validAicNum, 0);
        Balance4DLoad(tmpSparseValue, sparseValidArray, balanceNum);
        for (int64_t idx = 0; idx < static_cast<int64_t>(validAicNum); ++idx) {
            sparseStartIdx[idx] = tmpSparseValue[idx];
        }
    }

    for (int64_t idx = 1; idx < static_cast<int64_t>(MAX_CORE_NUM_REGBASE); ++idx) {
        if (sparseStartIdx[idx] == 0) {
            sparseStartIdx[idx] = static_cast<int64_t>(sparseValidArray.size()); // 赋值为s1最大值
        }
    }
    return true;
}

void SparseLightningIndexerKLLossGradTilingGeneralRegbase::SetSparseParamsRegbase(int64_t maxCoreNum)
{
    std::vector<int64_t> sparseValidArray(sliGradMultiCoreParams_->get_totalSize(), 0);
    InitSparseValidArray(sparseValidArray);
    SetSparseStartIdx(sparseValidArray, maxCoreNum);
}

// 计算S1的总个数
int64_t SparseLightningIndexerKLLossGradTilingGeneralRegbase::CalcTotalSize()
{
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return realT1Size;
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        return static_cast<int64_t>(bSize) * static_cast<int64_t>(s1Size);
    }
    return 0; // 什么也不走就返回0
}

void SparseLightningIndexerKLLossGradTilingGeneralRegbase::SetMultiCoreParamsRegbase(int64_t totalSize, int64_t coreNum)
{
    int64_t actualUsedCoreNum = std::min(totalSize, static_cast<int64_t>(coreNum));
    sliGradMultiCoreParams_->set_coreNum(static_cast<int32_t>(aicNum));
    sliGradMultiCoreParams_->set_totalSize(totalSize);
    sliGradMultiCoreParams_->set_splitFactorSize(CeilDivision(totalSize, actualUsedCoreNum));
}

void SparseLightningIndexerKLLossGradTilingGeneralRegbase::InitOutputSplit()
{
    SLIGradInitOutputParamsRegbase* initoutput = &tilingData->initOutputParams;
    auto& dKeyIndexShape = context_->GetOutputShape(D_KEY_OUTPUT_INDEX)->GetStorageShape();
    int64_t totalsize = 0;
    uint32_t singlecoresize = 0;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        int64_t dsizeDkeyindex = dKeyIndexShape.GetDim(2); // TND场景下D为第二个维度
        int64_t totalT2Size = dKeyIndexShape.GetDim(0);    // T为第一个维度
        totalsize = totalT2Size * static_cast<int64_t>(dsizeDkeyindex);
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        int64_t dsizeDkeyindex = dKeyIndexShape.GetDim(3); // BSND场景下D为第三个维度
        int64_t totals2Size = dKeyIndexShape.GetDim(1);    // s为第二个维度
        totalsize = static_cast<int64_t>(bSize) * totals2Size * dsizeDkeyindex;
    }
    // 单个核均分元素数量
    singlecoresize = static_cast<uint32_t>(
        CeilDivision(totalsize, static_cast<int64_t>(aivNum))); // 输出k-index总大小TD或者BSD 除以 总的aiv核数 向上取整
    initoutput->set_singleCoreSize(singlecoresize);
    initoutput->set_totalOutputSize(totalsize);
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::DoCastTiling()
{
    // TND has a flattened sequence dimension; do not form an unused B*T product.
    const int64_t castBatchSize = tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND ? 1 : static_cast<int64_t>(bSize);
    // softmaxOut、dw、dq
    int64_t dAlign16 = (static_cast<int64_t>(sliGradBaseParams_->get_dSizeQueryIndex()) + 15) >> 4 << 4;
    // query
    int64_t allNumQuery = castBatchSize * static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                          static_cast<int64_t>(sliGradBaseParams_->get_gSizeQueryIndex()) *
                          static_cast<int64_t>(sliGradBaseParams_->get_s1Size()) * dAlign16;
    // TND时候要按照真实的query的num数计算
    if (sliGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumQuery = static_cast<int64_t>(sliGradBaseParams_->get_t1Size()) *
                      static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                      static_cast<int64_t>(sliGradBaseParams_->get_gSizeQueryIndex()) * dAlign16;
    }

    // weight
    int64_t allNumWeight = castBatchSize * static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                           static_cast<int64_t>(sliGradBaseParams_->get_s1Size()) *
                           static_cast<int64_t>(sliGradBaseParams_->get_gSizeQueryIndex());
    // TND时候要按照真实的cmp_softmax_l1的num数计算
    if (sliGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumWeight = static_cast<int64_t>(sliGradBaseParams_->get_t1Size()) *
                       static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                       static_cast<int64_t>(sliGradBaseParams_->get_gSizeQueryIndex());
    }

    // softmaxOut
    int64_t allNumSoftmaxOut = castBatchSize * static_cast<int64_t>(sliGradBaseParams_->get_s1Size()) *
                               static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                               static_cast<int64_t>(sliGradBaseParams_->get_kSize());
    // TND时候要按照真实的softmaxOut的num数计算
    if (sliGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumSoftmaxOut = static_cast<int64_t>(sliGradBaseParams_->get_t1Size()) *
                           static_cast<int64_t>(sliGradBaseParams_->get_n2Size()) *
                           static_cast<int64_t>(sliGradBaseParams_->get_kSize());
    }
    uint32_t typeSize = B16;
    uint32_t usedCoreNum = aivNum;
    uint32_t coreNum = aicNum;
    constexpr uint32_t postNzCoexNode = 12;
    constexpr uint32_t blockSize = 32;
    constexpr uint32_t postNzReservedN = 1;

    uint32_t postUbBaseSize = 0;
    uint32_t qPostBaseNum = 0;
    int64_t nzReservedSize = 0;
    int64_t curPostCoexNode = postNzCoexNode;
    postUbBaseSize = (aicoreParams_.ubSize - 2 * nzReservedSize) / curPostCoexNode / // 开DB预留2份nzReservedSize
                     BASE_LEN_256 * BASE_LEN_256;
    OP_LOGI(context_, "DoCastTiling postUbBaseSize: %ld.", postUbBaseSize);
    qPostBaseNum = 128 * 128;
    OP_LOGI(context_, "DoCastTiling qPostBaseNum: %ld.", qPostBaseNum);

    OP_CHECK_IF(qPostBaseNum == 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "qPostBaseNum is 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(usedCoreNum == 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "castUsedCoreNum is 0."),
                return ge::GRAPH_FAILED);

    int64_t qPreBlockFactor = (allNumQuery + usedCoreNum - 1) / usedCoreNum;
    int64_t qPreBlockTotal = (allNumQuery + qPreBlockFactor - 1) / qPreBlockFactor;
    int64_t qPreBlockTailTmp = allNumQuery % qPreBlockFactor;
    int64_t qPreBlockTail = qPreBlockTailTmp == 0 ? qPreBlockFactor : qPreBlockTailTmp;

    int64_t weightPreBlockFactor = 0;
    int64_t weightPreBlockTotal = 0;
    int64_t weightPreBlockTailTmp = 0;
    int64_t weightPreBlockTail = 0;
    if (allNumWeight != 0) {
        weightPreBlockFactor = (allNumWeight + usedCoreNum - 1) / usedCoreNum;
        weightPreBlockTotal = (allNumWeight + weightPreBlockFactor - 1) / weightPreBlockFactor;
        weightPreBlockTailTmp = allNumWeight % weightPreBlockFactor;
        weightPreBlockTail = weightPreBlockTailTmp == 0 ? weightPreBlockFactor : weightPreBlockTailTmp;
    }

    int64_t softmaxOutPreBlockFactor = 0;
    int64_t softmaxOutPreBlockTotal = 0;
    int64_t softmaxOutPreBlockTailTmp = 0;
    int64_t softmaxOutPreBlockTail = 0;
    if (allNumSoftmaxOut != 0) {
        softmaxOutPreBlockFactor = (allNumSoftmaxOut + usedCoreNum - 1) / usedCoreNum;
        softmaxOutPreBlockTotal = (allNumSoftmaxOut + softmaxOutPreBlockFactor - 1) / softmaxOutPreBlockFactor;
        softmaxOutPreBlockTailTmp = allNumSoftmaxOut % softmaxOutPreBlockFactor;
        softmaxOutPreBlockTail = softmaxOutPreBlockTailTmp == 0 ? softmaxOutPreBlockFactor : softmaxOutPreBlockTailTmp;
    }

    sliGradMultiCoreParams_->set_postUbBaseSize(postUbBaseSize);

    sliGradMultiCoreParams_->set_qPreBlockFactor(qPreBlockFactor);
    sliGradMultiCoreParams_->set_qPreBlockTotal(qPreBlockTotal);
    sliGradMultiCoreParams_->set_qPreBlockTail(qPreBlockTail);

    sliGradMultiCoreParams_->set_weightPreBlockFactor(weightPreBlockFactor);
    sliGradMultiCoreParams_->set_weightPreBlockTotal(weightPreBlockTotal);
    sliGradMultiCoreParams_->set_weightPreBlockTail(weightPreBlockTail);

    sliGradMultiCoreParams_->set_softmaxOutPreBlockFactor(softmaxOutPreBlockFactor);
    sliGradMultiCoreParams_->set_softmaxOutPreBlockTotal(softmaxOutPreBlockTotal);
    sliGradMultiCoreParams_->set_softmaxOutPreBlockTail(softmaxOutPreBlockTail);

    dqWorkspaceLen = (allNumQuery * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;
    dwWorkspaceLen = (allNumWeight * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;
    softmaxOutWorkspaceLen = (allNumSoftmaxOut * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::DoOpTiling()
{
    context_->SetScheduleMode(1);
    OP_LOGD(context_, "try template[%s]", templateName);
    // 无多余操作，分核，目前只实现TND场景分核
    int64_t totalSize = CalcTotalSize();
    SetMultiCoreParamsRegbase(totalSize, static_cast<int64_t>(aicNum));
    context_->SetBlockDim(aicNum); // 使用的核数确定

    std::vector<int64_t> shapeVec = {1, kSize};
    ge::Shape srcShape(shapeVec);
    int64_t softmaxTmpBufferSize = BUFFER_SIZE_BYTE_32K; // 需要32KB
    if (kSize > BUFFER_SIZE_BYTE_2K) {
        softmaxTmpBufferSize = BUFFER_SIZE_BYTE_33K; // kSize >2048 需要33kB
    }
    SoftMaxTilingFunc(srcShape, 4, softmaxTmpBufferSize, tilingData->vectorParams.softmaxYTilingData);

    SetSparseParamsRegbase(static_cast<int64_t>(aicNum));
    InitOutputSplit(); // output分核
    auto status = DoCastTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    OP_LOGD(context_, "ending template[%s]", templateName);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::PostTiling()
{
    OP_LOGI(context_, "====================================== BASE PARAMS ===========================================");
    OP_LOGI(context_, "sliGradBaseParams_.bSize = [%ld]", sliGradBaseParams_->get_bSize());
    OP_LOGI(context_, "sliGradBaseParams_.cmpRatio = [%ld]", sliGradBaseParams_->get_cmpRatio());
    OP_LOGI(context_, "sliGradBaseParams_.dSizeQueryIndex = [%ld]", sliGradBaseParams_->get_dSizeQueryIndex());
    OP_LOGI(context_, "sliGradBaseParams_.gSizeQueryIndex = [%ld]", sliGradBaseParams_->get_gSizeQueryIndex());
    OP_LOGI(context_, "sliGradBaseParams_.kSize = [%ld]", sliGradBaseParams_->get_kSize());
    OP_LOGI(context_, "sliGradBaseParams_.layoutType = [%ld]", sliGradBaseParams_->get_layoutType());
    OP_LOGI(context_, "sliGradBaseParams_.n2Size = [%ld]", sliGradBaseParams_->get_n2Size());
    OP_LOGI(context_, "sliGradBaseParams_.s1Size = [%ld]", sliGradBaseParams_->get_s1Size());
    OP_LOGI(context_, "==================================== MULTI CORE PARAMS =======================================");
    OP_LOGI(context_, "sliGradMultiCoreParams_.coreNum = [%ld]", sliGradMultiCoreParams_->get_coreNum());
    OP_LOGI(context_, "sliGradMultiCoreParams_.splitFactorSize = [%ld]",
            sliGradMultiCoreParams_->get_splitFactorSize());
    OP_LOGI(context_, "sliGradMultiCoreParams_.totalSize = [%ld]", sliGradMultiCoreParams_->get_totalSize());
    OP_LOGI(context_, "===================================== INIT OUTPUT PARAMS =====================================");
    SLIGradInitOutputParamsRegbase* initoutput = &tilingData->initOutputParams;
    OP_LOGI(context_, "initoutput.singleCoreSize = [%ld]", initoutput->get_singleCoreSize());
    OP_LOGI(context_, "initoutput.totalOutputSize = [%ld]", initoutput->get_totalOutputSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t SparseLightningIndexerKLLossGradTilingGeneralRegbase::GetTilingKey() const
{
    bool hasCuSeqlensQ = true;
    bool hasCuSeqlensK = true;
    bool hasSequsedQ = true;
    bool hasSequsedK = true;
    bool hasCmpResidualK = true;
    if (context_->GetOptionalInputTensor(CU_SEQLENS_QUERY_INPUT_INDEX) == nullptr) {
        hasCuSeqlensQ = false;
    }
    if (context_->GetOptionalInputTensor(CU_SEQLENS_KEY_INPUT_INDEX) == nullptr) {
        hasCuSeqlensK = false;
    }
    if (context_->GetOptionalInputTensor(SEQUSED_QUERY_INPUT_INDEX) == nullptr) {
        hasSequsedQ = false;
    }
    if (context_->GetOptionalInputTensor(SEQUSED_KEY_INPUT_INDEX) == nullptr) {
        hasSequsedK = false;
    }
    if (context_->GetOptionalInputTensor(CMP_RESIDUAL_KEY_INPUT_INDEX) == nullptr) {
        hasCmpResidualK = false;
    }
    const bool residentPipeline = !deterministic && kSize <= BUFFER_SIZE_BYTE_1K;
    return GET_TPL_TILING_KEY(static_cast<uint8_t>(topKRange), static_cast<uint8_t>(tilingKeyLayout),
                              static_cast<uint8_t>(tilingKeyLayout), static_cast<uint8_t>(sparseMode),
                              static_cast<uint8_t>(hasCuSeqlensQ), static_cast<uint8_t>(hasCuSeqlensK),
                              static_cast<uint8_t>(hasSequsedQ), static_cast<uint8_t>(hasSequsedK),
                              static_cast<uint8_t>(hasCmpResidualK), static_cast<uint8_t>(deterministic),
                              static_cast<uint8_t>(residentPipeline), static_cast<uint8_t>(residentPipeline));
}

ge::graphStatus SparseLightningIndexerKLLossGradTilingGeneralRegbase::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    int64_t kSizeAlign128 = (static_cast<int64_t>(kSize) + 127) >> 7 << 7;
    int64_t reduceSumOffset = kSizeAlign128 * static_cast<int64_t>(sizeof(float));
    int64_t reluOffset = static_cast<int64_t>(gSizeQueryIndex) * kSizeAlign128 * static_cast<int64_t>(sizeof(float));
    int64_t gatherSYOffset = kSizeAlign128 * static_cast<int64_t>(dSizeQueryIndex) * 2; // 2代表输入D类型大小
    int64_t bmm3Size = static_cast<int64_t>(kSize) * static_cast<int64_t>(dSizeQueryIndex) *
                       static_cast<int64_t>(sizeof(float)) * PING_PONG_VALUE;

    int64_t scatterAddOutSize;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        scatterAddOutSize =
            accumS2 * static_cast<int64_t>(dSizeQueryIndex) * static_cast<int64_t>(sizeof(float)); // batch
    } else {
        scatterAddOutSize = static_cast<int64_t>(bSize) * static_cast<int64_t>(s2Size) *
                            static_cast<int64_t>(dSizeQueryIndex) * static_cast<int64_t>(sizeof(float)); // batch
    }

    int64_t singlecoreTotalSize = PING_PONG_VALUE * reduceSumOffset + reluOffset + gatherSYOffset;
    int64_t multicoreTotalsize = 0;
    if (deterministic) {
        multicoreTotalsize =
            (singlecoreTotalSize + bmm3Size) * static_cast<int64_t>(sliGradMultiCoreParams_->get_coreNum()) +
            scatterAddOutSize * 2;
    } else {
        multicoreTotalsize =
            singlecoreTotalSize * static_cast<int64_t>(sliGradMultiCoreParams_->get_coreNum()) + scatterAddOutSize;
    }
    workspaces[0] = static_cast<size_t>(multicoreTotalsize) + WORK_SPACE_RESERVE_SIZE; // 预留16M空间必须加;
    OP_LOGW(context_, "workspace size:[%ld], multicoreTotalsize:[%ld]", workspaces[0], multicoreTotalsize);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(SparseLightningIndexerKLLossGrad,
                                   SparseLightningIndexerKLLossGradTilingGeneralRegbase,
                                   static_cast<int32_t>(Ops::Base::DAV_3510), 1);
} // namespace optiling
