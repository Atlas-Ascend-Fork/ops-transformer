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
 * \file dense_lightning_indexer_kl_loss_grad_tiling_general_regbase.cpp
 * \brief
 */

#include "dense_lightning_indexer_kl_loss_grad_tiling_general_regbase.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/dense_lightning_indexer_kl_loss_grad_metadata_arch35.h"
#include <tiling/tiling_api.h>
#include <limits>
#include <string>

using namespace ge;
using namespace AscendC;

namespace optiling {
static const int64_t PING_PONG_VALUE = 2L;
static const int64_t THREE_BUFFER_VALUE = 3L;
static const int64_t GM_ALIGN = 512;
static const int32_t FRACTAL_NUM = 16L;
static constexpr size_t WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024;
static constexpr uint32_t B32 = 4; // 4B
static constexpr uint32_t B16 = 2;
static constexpr uint32_t BASE_LEN_256 = 256;
static constexpr uint32_t BLOCK_SIZE = 128;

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
static constexpr uint32_t NQUERYINDEX_SIZE_128 = 128;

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

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::ValidateRequiredInputs()
{
    auto queryDesc = context_->GetInputDesc(QUERY_INPUT_INDEX);
    auto keyDesc = context_->GetInputDesc(KEY_INPUT_INDEX);
    auto weightDesc = context_->GetInputDesc(WEIGHT_INPUT_INDEX);
    auto attnSoftmaxL1NormDesc = context_->GetInputDesc(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX);
    auto lseDesc = context_->GetInputDesc(SOFTMAX_LSE_INPUT_INDEX);

    OP_CHECK_IF(queryDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "q"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "k"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "w"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(attnSoftmaxL1NormDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attn_softmax_l1_norm"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(lseDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_lse"), return ge::GRAPH_FAILED);

    auto metadataTensor = context_->GetOptionalInputTensor(METADATA_INPUT_INDEX);
    auto metadataDesc = context_->GetOptionalInputDesc(METADATA_INPUT_INDEX);
    OP_CHECK_IF(metadataTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);

    // metadata由DenseLightningIndexerKLLossGradMetadata算子生成，长度固定
    const gert::Shape& metadataShape = metadataTensor->GetStorageShape();
    OP_CHECK_IF(
        metadataShape.GetDimNum() != 1UL,
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "metadata", std::to_string(metadataShape.GetDimNum()).c_str(), "1"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataShape.GetDim(0) != static_cast<int64_t>(DLIKG_METADATA_SIZE),
                OP_LOGE_FOR_INVALID_SHAPE(opName, "metadata", Ops::Base::ToString(metadataShape).c_str(),
                                          ("[" + std::to_string(DLIKG_METADATA_SIZE) + "]").c_str()),
                return ge::GRAPH_FAILED);

    // layout相关的校验依赖attr，放在AnalyzeAttrs中处理
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::CheckOutShape(gert::Shape& inputshape,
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
ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::CheckOutPut()
{
    const size_t layoutLen = strlen(layoutQuery);
    const char* inputNames[] = {"q", "k", "w", "attn_softmax_l1_norm", "softmax_lse"};
    const size_t expectedRanks[] = {layoutLen, layoutLen, layoutLen - 1, layoutLen, layoutLen - 1};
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
    const size_t outputInputIndices[] = {0, 1, 2, 3};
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

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::CheckContext()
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
    auto attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX);
    auto softmaxLseShape = context_->GetInputShape(SOFTMAX_LSE_INPUT_INDEX);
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
    OP_CHECK_IF(attnSoftmaxL1Shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attn_softmax_l1_norm"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxLseShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_lse"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dQueryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dq"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dKeyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dk"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dWeightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dw"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxOutShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_out"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());

    return ge::GRAPH_SUCCESS;
}

bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeAttrs()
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
    // TND下AnalyzeDimLayout会直接解引用cuSeqlens，此处必须拦截
    OP_CHECK_IF(
        strcmp(layoutQuery, "TND") == 0 && context_->GetOptionalInputTensor(CU_SEQLENS_QUERY_INPUT_INDEX) == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens_q"), return false);
    OP_CHECK_IF(
        strcmp(layoutKey, "TND") == 0 && context_->GetOptionalInputTensor(CU_SEQLENS_KEY_INPUT_INDEX) == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens_k"), return false);
    OP_CHECK_IF((sparseModeValue != SPARSE_MODE_SIZE_3 && sparseModeValue != SPARSE_MODE_SIZE_0),
                OP_LOGE_FOR_INVALID_VALUE(opName, "mask_mode", std::to_string(sparseModeValue).c_str(), "0 or 3"),
                return false);
    OP_CHECK_IF((cmpRatioValue < CMP_RATIO_1 || cmpRatioValue > CMP_RATIO_128),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "cmp_ratio", std::to_string(cmpRatioValue).c_str(),
                                                      "cmp_ratio must be in [1, 128]"),
                return false);
    OP_CHECK_IF((sparseModeValue == SPARSE_MODE_SIZE_3 && cmpRatioValue != 1 && cmpResidualK == nullptr),
                OP_LOGE_WITH_INVALID_INPUT(opName, "cmp_residual_k"), return false);

    sparseMode = sparseModeValue;
    cmpRatio = cmpRatioValue;
    OP_LOGD(context_, "attrs: layout_query[%s] layout_key[%s] mask_mode[%d] cmp_ratio[%d].", layoutQuery, layoutKey,
            sparseMode, cmpRatio);

    if (CheckOutPut() == ge::GRAPH_FAILED) {
        return false;
    }
    return true;
}

bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeDimLayout(const gert::Shape& queryIndexShape,
                                                                           const gert::Shape& keyIndexShape,
                                                                           const gert::Shape& weightsShape,
                                                                           const gert::Shape& attnSoftmaxL1Shape,
                                                                           size_t layoutLen)
{
    if (layoutLen == 3UL) {
        if (layoutQuery[0] == 'T' && layoutQuery[1] == 'N' && layoutQuery[2] == 'D') {
            const int64_t t1Dim = queryIndexShape.GetDim(0);
            const int64_t t2Dim = keyIndexShape.GetDim(0);
            OP_CHECK_IF(t1Dim < 1 || t1Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The T1 dimension must be in [1, INT32_MAX]"),
                        return false);
            OP_CHECK_IF(t2Dim < 1 || t2Dim > std::numeric_limits<int32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "k", Ops::Base::ToString(keyIndexShape).c_str(),
                                                              "The T2 dimension must be in [1, INT32_MAX]"),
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
            gSizeQueryIndex = queryIndexShape.GetDim(1) / n2Size;
            dSizeQueryIndex = queryIndexShape.GetDim(2);
            OP_CHECK_IF(dSizeQueryIndex != 128,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "q", Ops::Base::ToString(queryIndexShape).c_str(),
                                                              "The head dimension must be 128"),
                        return false);
            OP_CHECK_IF(attnSoftmaxL1Shape.GetDim(2) > std::numeric_limits<uint32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                              Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                              "The last dimension max_seqlen_k must fit UINT32"),
                        return false);
            maxSeqlenK = attnSoftmaxL1Shape.GetDim(2);
            tilingData->baseParams.set_maxSeqlenK(static_cast<uint32_t>(maxSeqlenK));
            topKRange = TopKRangeRegbase::RANGE_0_2K;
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
            OP_CHECK_IF(attnSoftmaxL1Shape.GetDim(3) > std::numeric_limits<uint32_t>::max(),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                              Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                              "The last dimension max_seqlen_k must fit UINT32"),
                        return false);
            maxSeqlenK = attnSoftmaxL1Shape.GetDim(3);
            tilingData->baseParams.set_maxSeqlenK(static_cast<uint32_t>(maxSeqlenK));
            topKRange = TopKRangeRegbase::RANGE_0_2K;
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_BSND;
        }
    } else {
        return false;
    }

    return true;
}

// 可选输入均按int32解析，未传入的跳过校验
bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeOptionalDtype()
{
    struct OptionalInput {
        uint32_t index;
        const char* name;
    };
    static const OptionalInput optionalInputs[] = {
        {CU_SEQLENS_QUERY_INPUT_INDEX, "cu_seqlens_q"},   {CU_SEQLENS_KEY_INPUT_INDEX, "cu_seqlens_k"},
        {SEQUSED_QUERY_INPUT_INDEX, "seqused_q"},         {SEQUSED_KEY_INPUT_INDEX, "seqused_k"},
        {CMP_RESIDUAL_KEY_INPUT_INDEX, "cmp_residual_k"}, {METADATA_INPUT_INDEX, "metadata"},
    };

    for (const auto& optionalInput : optionalInputs) {
        // 未传入的可选输入tensor为空指针，无需校验
        if (context_->GetOptionalInputTensor(optionalInput.index) == nullptr) {
            continue;
        }
        auto desc = context_->GetOptionalInputDesc(optionalInput.index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, optionalInput.name), return false);
        auto dtype = desc->GetDataType();
        OP_CHECK_IF(dtype != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE(opName, optionalInput.name,
                                              ge::TypeUtils::DataTypeToSerialString(dtype).c_str(), "INT32"),
                    return false);
    }
    return true;
}

// 对每一个输入参数的变量类型进行对比校验
bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeDtype()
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
                                    {SOFTMAX_LSE_INPUT_INDEX, "softmax_lse", ge::DT_FLOAT}};
    for (const auto& rule : rules) {
        const auto* desc = context_->GetInputDesc(rule.index);
        OP_CHECK_IF(desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, rule.name), return false);
        OP_CHECK_IF(desc->GetDataType() != rule.dtype,
                    OP_LOGE_FOR_INVALID_DTYPE(opName, rule.name,
                                              ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                              ge::TypeUtils::DataTypeToSerialString(rule.dtype).c_str()),
                    return false);
    }
    return AnalyzeOptionalDtype();
}

// 输入shape进行交叉验证，防止数据错误输入
bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::CrossShapeVerify()
{
    auto queryIndexShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto keyIndexShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX)->GetStorageShape();
    auto softmaxLseShape = context_->GetInputShape(SOFTMAX_LSE_INPUT_INDEX)->GetStorageShape();
    // 下面数字对应shape输入位置
    if (layoutQuery[0] == 'T' && layoutQuery[1] == 'N' && layoutQuery[2] == 'D') {
        int64_t t1Len = queryIndexShape[0];
        int64_t n1Len = queryIndexShape[1];
        int64_t t2Len = keyIndexShape[0];
        int64_t n2Len = keyIndexShape[1];
        // 验证T1
        OP_CHECK_IF(weightsShape[0] != t1Len || softmaxLseShape[1] != t1Len || attnSoftmaxL1Shape[0] != t1Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w, attn_softmax_l1_norm, softmax_lse",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape,
                                                                            &attnSoftmaxL1Shape, &softmaxLseShape})
                            .c_str(),
                        "The T1 dimensions of these inputs must match"),
                    return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(queryIndexShape[1] < NQUERYINDEX_SIZE_1 || queryIndexShape[1] > NQUERYINDEX_SIZE_128,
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
        OP_CHECK_IF(
            softmaxLseShape[0] != NKEYINDEX_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_lse", Ops::Base::ToString(softmaxLseShape).c_str(),
                                                  "The key head dimension N2 must be 1"),
            return false);
        OP_CHECK_IF(attnSoftmaxL1Shape[1] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                          Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        // 验证N2
        OP_CHECK_IF(softmaxLseShape[0] != keyIndexShape[1] || attnSoftmaxL1Shape[1] != keyIndexShape[1],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "k, attn_softmax_l1_norm, softmax_lse",
                        Ops::Base::ToString(
                            std::vector<const gert::Shape*>{&keyIndexShape, &attnSoftmaxL1Shape, &softmaxLseShape})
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
    } else if (layoutQuery[0] == 'B' && layoutQuery[1] == 'S' && layoutQuery[2] == 'N' && layoutQuery[3] == 'D') {
        int64_t bLen = queryIndexShape[0];
        int64_t s1Len = queryIndexShape[1];
        int64_t n1Len = queryIndexShape[2];
        int64_t s2Len = keyIndexShape[1];
        int64_t n2Len = keyIndexShape[2];

        // 验证B
        OP_CHECK_IF(
            keyIndexShape[0] != bLen || weightsShape[0] != bLen || softmaxLseShape[0] != bLen ||
                attnSoftmaxL1Shape[0] != bLen,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "q, k, w, attn_softmax_l1_norm, softmax_lse",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape, &weightsShape,
                                                                    &attnSoftmaxL1Shape, &softmaxLseShape})
                    .c_str(),
                "The batch dimensions of these inputs must match"),
            return false);
        // 验证s1
        OP_CHECK_IF(weightsShape[1] != s1Len || softmaxLseShape[2] != s1Len || attnSoftmaxL1Shape[1] != s1Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "q, w, attn_softmax_l1_norm, softmax_lse",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape,
                                                                            &attnSoftmaxL1Shape, &softmaxLseShape})
                            .c_str(),
                        "The query sequence dimensions of these inputs must match"),
                    return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(n1Len < NQUERYINDEX_SIZE_1 || n1Len > NQUERYINDEX_SIZE_128,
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
        OP_CHECK_IF(
            softmaxLseShape[1] != NKEYINDEX_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_lse", Ops::Base::ToString(softmaxLseShape).c_str(),
                                                  "The key head dimension N2 must be 1"),
            return false);
        OP_CHECK_IF(attnSoftmaxL1Shape[2] != NKEYINDEX_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "attn_softmax_l1_norm",
                                                          Ops::Base::ToString(attnSoftmaxL1Shape).c_str(),
                                                          "The key head dimension N2 must be 1"),
                    return false);
        // 验证N2
        OP_CHECK_IF(softmaxLseShape[1] != n2Len || attnSoftmaxL1Shape[2] != n2Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "k, attn_softmax_l1_norm, softmax_lse",
                        Ops::Base::ToString(
                            std::vector<const gert::Shape*>{&keyIndexShape, &attnSoftmaxL1Shape, &softmaxLseShape})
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
        // 验证S2：kernel 以 attnSoftmaxL1Norm 的 maxSeqlenK 作为行宽写 softmaxOut，
        // 若 key 的 S2 更大，会越过 softmaxOut 张量边界，必须在 host 侧拒绝。
        OP_CHECK_IF(
            attnSoftmaxL1Shape[3] != s2Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "k, attn_softmax_l1_norm",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&keyIndexShape, &attnSoftmaxL1Shape}).c_str(),
                "The key sequence dimensions S2 of these inputs must match"),
            return false);
    }
    return true;
}

// 5个可选输入均为1维，长度需与bSize推导出的B保持一致；未传入的跳过
bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::CheckOptionalShape()
{
    struct OptionalShapeRule {
        uint32_t index;
        const char* name;
        int64_t expectLen;
    };
    // cu_seqlens为累积长度，元素数为B+1；其余按batch给出，元素数为B
    const int64_t cuSeqlensLen = static_cast<int64_t>(bSize) + 1;
    const int64_t perBatchLen = static_cast<int64_t>(bSize);
    const OptionalShapeRule rules[] = {
        {CU_SEQLENS_QUERY_INPUT_INDEX, "cu_seqlens_q", cuSeqlensLen},
        {CU_SEQLENS_KEY_INPUT_INDEX, "cu_seqlens_k", cuSeqlensLen},
        {SEQUSED_QUERY_INPUT_INDEX, "seqused_q", perBatchLen},
        {SEQUSED_KEY_INPUT_INDEX, "seqused_k", perBatchLen},
        {CMP_RESIDUAL_KEY_INPUT_INDEX, "cmp_residual_k", perBatchLen},
    };

    for (const auto& rule : rules) {
        auto tensor = context_->GetOptionalInputTensor(rule.index);
        if (tensor == nullptr) {
            continue;
        }
        const gert::Shape& shape = tensor->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != 1UL,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName, rule.name, std::to_string(shape.GetDimNum()).c_str(), "1"),
                    return false);
        OP_CHECK_IF(shape.GetDim(0) != rule.expectLen,
                    OP_LOGE_FOR_INVALID_SHAPE(opName, rule.name, Ops::Base::ToString(shape).c_str(),
                                              ("[" + std::to_string(rule.expectLen) + "]").c_str()),
                    return false);
    }
    return true;
}

bool DenseLightningIndexerKLLossGradTilingGeneralRegbase::AnalyzeLayout()
{
    auto& queryIndexShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto& keyIndexShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto& weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto& attnSoftmaxL1Shape = context_->GetInputShape(ATTN_SOFTMAX_L1_NORM_INPUT_INDEX)->GetStorageShape();
    auto& softmaxLseShape = context_->GetInputShape(SOFTMAX_LSE_INPUT_INDEX)->GetStorageShape();

    size_t layoutLen = strlen(layoutQuery);
    OP_CHECK_IF(!CrossShapeVerify(), OP_LOGE_WITHOUT_REPORT(opName, "CrossShapeVerify Failed"), return false);
    OP_CHECK_IF(!AnalyzeDimLayout(queryIndexShape, keyIndexShape, weightsShape, attnSoftmaxL1Shape, layoutLen),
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
    // bSize在AnalyzeDimLayout中得出，可选输入的长度校验必须放在其后
    OP_CHECK_IF(!CheckOptionalShape(), OP_LOGE_WITHOUT_REPORT(opName, "CheckOptionalShape failed."), return false);
    return true;
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const DenseLightningIndexerKLLossGradCompileInfo*>(context_->GetCompileInfo());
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

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::GetShapeAttrsInfo()
{
    opName = context_->GetNodeName();
    OP_LOGD(opName, "TilingContext: %s.", GetTilingContextDebugStr().c_str());

    if (ValidateRequiredInputs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(opName, "invalid context."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeLayout(),
                OP_LOGE_WITHOUT_REPORT(opName, "fail to analyze context info."), return ge::GRAPH_FAILED);
    // 将基本输入参数传给tilingdata
    dlikGradBaseParams_->set_bSize(bSize);
    dlikGradBaseParams_->set_t1Size(t1Size);
    dlikGradBaseParams_->set_t2Size(t2Size);
    dlikGradBaseParams_->set_n2Size(n2Size);
    dlikGradBaseParams_->set_gSizeQueryIndex(gSizeQueryIndex);
    dlikGradBaseParams_->set_s1Size(s1Size);
    dlikGradBaseParams_->set_s2Size(s2Size);
    dlikGradBaseParams_->set_dSizeQueryIndex(dSizeQueryIndex);
    dlikGradBaseParams_->set_sparseMode(sparseMode);
    dlikGradBaseParams_->set_cmpRatio(cmpRatio);

    OP_LOGD(context_,
            "INPUTPARAM bsize:[%d], n2Size:[%d], gSizeQueryIndex:[%d],"
            "s1Size:[%d], s2Size:[%d], dSizeQueryIndex:[%d],"
            "sparseMode:[%d], cmpRatio:[%d].",
            bSize, n2Size, gSizeQueryIndex, s1Size, s2Size, dSizeQueryIndex, sparseMode, cmpRatio);

    return ge::GRAPH_SUCCESS;
}

// 计算S1的总个数
int64_t DenseLightningIndexerKLLossGradTilingGeneralRegbase::CalcTotalSize()
{
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return realT1Size;
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        return static_cast<int64_t>(bSize) * static_cast<int64_t>(s1Size);
    }
    return 0;
}

void DenseLightningIndexerKLLossGradTilingGeneralRegbase::SetMultiCoreParamsRegbase(int64_t totalSize, int64_t coreNum)
{
    int64_t actualUsedCoreNum = std::min(totalSize, static_cast<int64_t>(coreNum));
    dlikGradMultiCoreParams_->set_coreNum(static_cast<int32_t>(aicNum));
    dlikGradMultiCoreParams_->set_totalSize(totalSize);
    dlikGradMultiCoreParams_->set_splitFactorSize(CeilDivision(totalSize, actualUsedCoreNum));
}

void DenseLightningIndexerKLLossGradTilingGeneralRegbase::InitOutputSplit()
{
    DLIKGradInitOutputParamsRegbase* initoutput = &tilingData->initOutputParams;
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

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::DoCastTiling()
{
    // TND has a flattened sequence dimension; do not form an unused B*T product.
    const int64_t castBatchSize = tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND ? 1 : static_cast<int64_t>(bSize);
    // softmaxOut、dw、dq
    int64_t dAlign16 = (static_cast<int64_t>(dlikGradBaseParams_->get_dSizeQueryIndex()) + 15) >> 4 << 4;
    // query
    int64_t allNumQuery = castBatchSize * static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                          static_cast<int64_t>(dlikGradBaseParams_->get_gSizeQueryIndex()) *
                          static_cast<int64_t>(dlikGradBaseParams_->get_s1Size()) * dAlign16;
    int64_t allNumS2 = castBatchSize * static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                       static_cast<int64_t>(dlikGradBaseParams_->get_s2Size());
    // TND时候要按照真实的query的num数计算
    if (dlikGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumQuery = static_cast<int64_t>(dlikGradBaseParams_->get_t1Size()) *
                      static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                      static_cast<int64_t>(dlikGradBaseParams_->get_gSizeQueryIndex()) * dAlign16;
        allNumS2 = static_cast<int64_t>(dlikGradBaseParams_->get_t2Size()) *
                   static_cast<int64_t>(dlikGradBaseParams_->get_n2Size());
    }
    int64_t allNumKey = allNumS2 * dAlign16;
    // weight
    int64_t allNumWeight = castBatchSize * static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                           static_cast<int64_t>(dlikGradBaseParams_->get_s1Size()) *
                           static_cast<int64_t>(dlikGradBaseParams_->get_gSizeQueryIndex());
    // TND时候要按照真实的cmp_softmax_l1的num数计算
    if (dlikGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumWeight = static_cast<int64_t>(dlikGradBaseParams_->get_t1Size()) *
                       static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                       static_cast<int64_t>(dlikGradBaseParams_->get_gSizeQueryIndex());
    }

    // softmaxOut
    int64_t allNumSoftmaxOut = castBatchSize * static_cast<int64_t>(dlikGradBaseParams_->get_s1Size()) *
                               static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                               static_cast<int64_t>(dlikGradBaseParams_->get_maxSeqlenK());
    // TND时候要按照真实的softmaxOut的num数计算
    if (dlikGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        allNumSoftmaxOut = static_cast<int64_t>(dlikGradBaseParams_->get_t1Size()) *
                           static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                           static_cast<int64_t>(dlikGradBaseParams_->get_maxSeqlenK());
    }
    uint32_t typeSize = B16;
    uint32_t usedCoreNum = aivNum;
    uint32_t coreNum = aicNum;
    constexpr uint32_t postNzCoexNode = 12;
    constexpr uint32_t blockSize = 32;
    constexpr uint32_t postNzReservedN = 1;

    uint32_t postUbBaseSize = 0;
    int64_t nzReservedSize = 0;
    int64_t curPostCoexNode = postNzCoexNode;
    postUbBaseSize = (aicoreParams_.ubSize - 2 * nzReservedSize) / curPostCoexNode / // 开DB预留2份nzReservedSize
                     BASE_LEN_256 * BASE_LEN_256;
    OP_LOGI(context_, "DoCastTiling postUbBaseSize: %ld.", postUbBaseSize);

    OP_CHECK_IF(usedCoreNum == 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "castUsedCoreNum is 0."),
                return ge::GRAPH_FAILED);

    int64_t qPreBlockFactor = (allNumQuery + usedCoreNum - 1) / usedCoreNum;
    int64_t qPreBlockTotal = (allNumQuery + qPreBlockFactor - 1) / qPreBlockFactor;
    int64_t qPreBlockTailTmp = allNumQuery % qPreBlockFactor;
    int64_t qPreBlockTail = qPreBlockTailTmp == 0 ? qPreBlockFactor : qPreBlockTailTmp;

    int64_t kPreBlockFactor = (allNumKey + usedCoreNum - 1) / usedCoreNum;
    int64_t kPreBlockTotal = (allNumKey + kPreBlockFactor - 1) / kPreBlockFactor;
    int64_t kPreBlockTailTmp = allNumKey % kPreBlockFactor;
    int64_t kPreBlockTail = kPreBlockTailTmp == 0 ? kPreBlockFactor : kPreBlockTailTmp;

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

    dlikGradMultiCoreParams_->set_postUbBaseSize(postUbBaseSize);

    dlikGradMultiCoreParams_->set_qPreBlockFactor(qPreBlockFactor);
    dlikGradMultiCoreParams_->set_qPreBlockTotal(qPreBlockTotal);
    dlikGradMultiCoreParams_->set_qPreBlockTail(qPreBlockTail);

    dlikGradMultiCoreParams_->set_kPreBlockFactor(kPreBlockFactor);
    dlikGradMultiCoreParams_->set_kPreBlockTotal(kPreBlockTotal);
    dlikGradMultiCoreParams_->set_kPreBlockTail(kPreBlockTail);

    dlikGradMultiCoreParams_->set_weightPreBlockFactor(weightPreBlockFactor);
    dlikGradMultiCoreParams_->set_weightPreBlockTotal(weightPreBlockTotal);
    dlikGradMultiCoreParams_->set_weightPreBlockTail(weightPreBlockTail);

    dlikGradMultiCoreParams_->set_softmaxOutPreBlockFactor(softmaxOutPreBlockFactor);
    dlikGradMultiCoreParams_->set_softmaxOutPreBlockTotal(softmaxOutPreBlockTotal);
    dlikGradMultiCoreParams_->set_softmaxOutPreBlockTail(softmaxOutPreBlockTail);

    int64_t kPostBlockFactor = (allNumS2 + usedCoreNum - 1) / usedCoreNum;
    int64_t kPostBlockTotal = (allNumS2 + kPostBlockFactor - 1) / kPostBlockFactor;
    int64_t kPostBlockTailTmp = allNumS2 % kPostBlockFactor;
    int64_t kPostBlockTail = kPostBlockTailTmp == 0 ? kPostBlockFactor : kPostBlockTailTmp;

    dlikGradMultiCoreParams_->set_kPostBlockFactor(kPostBlockFactor);
    dlikGradMultiCoreParams_->set_kPostBlockTotal(kPostBlockTotal);
    dlikGradMultiCoreParams_->set_kPostBlockTail(kPostBlockTail);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::DoOpTiling()
{
    context_->SetScheduleMode(1);
    OP_LOGD(context_, "try template[%s]", templateName);
    int64_t totalSize = CalcTotalSize();
    SetMultiCoreParamsRegbase(totalSize, static_cast<int64_t>(aicNum));
    context_->SetBlockDim(aicNum); // 使用的核数确定

    auto status = DoCastTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    OP_LOGD(context_, "ending template[%s]", templateName);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t DenseLightningIndexerKLLossGradTilingGeneralRegbase::GetTilingKey() const
{
    bool hasCuSeqlensQ = context_->GetOptionalInputTensor(CU_SEQLENS_QUERY_INPUT_INDEX) != nullptr;
    bool hasCuSeqlensK = context_->GetOptionalInputTensor(CU_SEQLENS_KEY_INPUT_INDEX) != nullptr;
    bool hasSequsedQ = context_->GetOptionalInputTensor(SEQUSED_QUERY_INPUT_INDEX) != nullptr;
    bool hasSequsedK = context_->GetOptionalInputTensor(SEQUSED_KEY_INPUT_INDEX) != nullptr;
    bool hasCmpResidualK = context_->GetOptionalInputTensor(CMP_RESIDUAL_KEY_INPUT_INDEX) != nullptr;
    return GET_TPL_TILING_KEY(static_cast<uint8_t>(topKRange), static_cast<uint8_t>(tilingKeyLayout),
                              static_cast<uint8_t>(tilingKeyLayout), static_cast<uint8_t>(sparseMode),
                              static_cast<uint8_t>(hasCuSeqlensQ), static_cast<uint8_t>(hasCuSeqlensK),
                              static_cast<uint8_t>(hasSequsedQ), static_cast<uint8_t>(hasSequsedK),
                              static_cast<uint8_t>(hasCmpResidualK), static_cast<uint8_t>(deterministic));
}

ge::graphStatus DenseLightningIndexerKLLossGradTilingGeneralRegbase::GetWorkspaceSize()
{
    int64_t coreNum = dlikGradMultiCoreParams_->get_coreNum();
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    int64_t s2BlockSize = 8192;
    const int64_t workspaceBatchSize =
        tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND ? 1 : static_cast<int64_t>(bSize);
    int64_t bmm3Size = workspaceBatchSize * static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                       static_cast<int64_t>(dlikGradBaseParams_->get_s2Size()) * static_cast<int64_t>(dSizeQueryIndex) *
                       static_cast<int64_t>(sizeof(float));
    // TND时候要按照真实的query的num数计算
    if (dlikGradBaseParams_->get_layoutType() == static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND)) {
        bmm3Size = static_cast<int64_t>(dlikGradBaseParams_->get_t2Size()) *
                   static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) * static_cast<int64_t>(dSizeQueryIndex) *
                   static_cast<int64_t>(sizeof(float));
    }
    int64_t bmm3WorkSpace = s2BlockSize * static_cast<int64_t>(dlikGradBaseParams_->get_n2Size()) *
                            static_cast<int64_t>(dSizeQueryIndex) * static_cast<int64_t>(sizeof(float));
    int64_t reduceSumOffset = BLOCK_SIZE * sizeof(float) * 2;
    int64_t singlecoreTotalSize = THREE_BUFFER_VALUE * reduceSumOffset;
    int64_t multicoreTotalsize = 0;
    if (deterministic) {
        singlecoreTotalSize = singlecoreTotalSize + THREE_BUFFER_VALUE * bmm3WorkSpace;
    }
    multicoreTotalsize = singlecoreTotalSize * static_cast<int64_t>(coreNum) + bmm3Size;
    int64_t workspaceOffsets = singlecoreTotalSize * coreNum;
    dlikGradBaseParams_->set_mm3ResWorkSpaceOffset(workspaceOffsets);
    workspaces[0] = static_cast<size_t>(multicoreTotalsize) + WORK_SPACE_RESERVE_SIZE; // 预留16M空间必须加;
    OP_LOGW(context_, "workspace size:[%ld], multicoreTotalsize:[%ld]", workspaces[0], multicoreTotalsize);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(DenseLightningIndexerKLLossGrad, DenseLightningIndexerKLLossGradTilingGeneralRegbase,
                                   static_cast<int32_t>(Ops::Base::DAV_3510), 1);
} // namespace optiling
