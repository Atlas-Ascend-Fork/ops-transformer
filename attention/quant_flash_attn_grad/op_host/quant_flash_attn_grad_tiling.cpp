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
 * \file quant_flash_attn_grad_tiling.cpp
 * \brief
 */
#include <string>
#include <set>
#include <limits>
#include <graph/utils/type_utils.h>
#include "quant_flash_attn_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"
#include "err/ops_err.h"

using namespace ge;
using namespace std;

namespace optiling {

constexpr int64_t QUERY_IDX = 0;
constexpr int64_t KEY_IDX = 1;
constexpr int64_t VALUE_IDX = 2;
constexpr int64_t DO_IDX = 3;
constexpr int64_t ATTN_OUT_IDX = 4;
constexpr int64_t Q_DESCALE_IDX = 5;
constexpr int64_t K_DESCALE_IDX = 6;
constexpr int64_t V_DESCALE_IDX = 7;
constexpr int64_t DO_DESCALE_IDX = 8;
constexpr int64_t P_SCALE_IDX = 9;
constexpr int64_t DS_SCALE_IDX = 10;
constexpr int64_t SOFTMAX_LSE = 11;
constexpr int64_t CU_SEQLENS_Q = 12;
constexpr int64_t CU_SEQLENS_KV = 13;
constexpr int64_t SEQUSED_Q = 14;
constexpr int64_t SEQUSED_KV = 15;
constexpr int64_t SINKS = 16;
constexpr int64_t METADATA = 18;
constexpr int64_t DQ_IDX = 0;
constexpr int64_t DK_IDX = 1;
constexpr int64_t DV_IDX = 2;
constexpr int64_t DSINK_IDX = 3;
constexpr int64_t QUANT_MODE_IDX = 0;
constexpr int64_t MASK_MODE = 2;
constexpr int64_t WIN_LEFT = 3;
constexpr int64_t WIN_RIGHT = 4;
constexpr int64_t MAX_SEQLEN_Q = 5;
constexpr int64_t MAX_SEQLEN_KV = 6;
constexpr int64_t WINDOW = 4;
constexpr int64_t LAYOUT_Q = 7;
constexpr int64_t LAYOUT_KV = 8;
constexpr int64_t MAIN_INPUT_COUNT = 5;
constexpr int64_t SUPPORTED_HEAD_DIM = 128;

static bool IsTnd(gert::TilingContext* context)
{
    auto layout = context->GetAttrs()->GetAttrPointer<char>(LAYOUT_Q);
    return layout != nullptr && std::string(layout) == "TND";
}

static ge::graphStatus ValidateTnd(gert::TilingContext* context, const string& opName)
{
    const auto& queryShape = context->GetInputShape(QUERY_IDX)->GetStorageShape();
    const auto& keyShape = context->GetInputShape(KEY_IDX)->GetStorageShape();
    int64_t prefixSize = 0;
    for (int64_t idx = 12; idx <= 13; ++idx) {
        auto desc = context->GetOptionalInputDesc(idx);
        auto shape = context->GetOptionalInputShape(idx);
        const char* name = idx == CU_SEQLENS_Q ? "cu_seqlens_q" : "cu_seqlens_kv";
        OP_CHECK_IF(desc == nullptr || shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, name),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE(
                        opName, name, ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(), "INT32"),
                    return ge::GRAPH_FAILED);
        const auto& seqShape = shape->GetStorageShape();
        OP_CHECK_IF(seqShape.GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName, name, std::to_string(seqShape.GetDimNum()).c_str(), "1"),
                    return ge::GRAPH_FAILED);
        auto count = seqShape.GetDim(0);
        OP_CHECK_IF(
            count < 2,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, name, Ops::Base::ToString(seqShape).c_str(),
                                                  "TND requires cumulative sequence lengths with shape [B+1], B >= 1"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(idx == CU_SEQLENS_KV && count != prefixSize,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "cu_seqlens_q, cu_seqlens_kv",
                        ("[" + std::to_string(prefixSize) + "], " + Ops::Base::ToString(seqShape)).c_str(),
                        "TND cumulative sequence lengths must have matching batch counts"),
                    return ge::GRAPH_FAILED);
        prefixSize = count;
    }
    OP_CHECK_IF(
        prefixSize - 1 > queryShape.GetDim(0) || prefixSize - 1 > keyShape.GetDim(0),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "q, k, cu_seqlens_q",
                                               (Ops::Base::ToString(queryShape) + ", " + Ops::Base::ToString(keyShape) +
                                                ", [" + std::to_string(prefixSize) + "]")
                                                   .c_str(),
                                               "Positive TND sequence lengths require Tq and Tkv >= B"),
        return ge::GRAPH_FAILED);
    auto lse = context->GetInputShape(SOFTMAX_LSE);
    OP_CHECK_IF(lse == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_lse"), return ge::GRAPH_FAILED);
    const auto& lseShape = lse->GetStorageShape();
    OP_CHECK_IF(lseShape.GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "softmax_lse", std::to_string(lseShape.GetDimNum()).c_str(), "2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        lseShape.GetDim(0) != queryShape.GetDim(1) || lseShape.GetDim(1) != queryShape.GetDim(0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_lse", Ops::Base::ToString(lseShape).c_str(),
                                              ("TND requires [N, Tq] = [" + std::to_string(queryShape.GetDim(1)) +
                                               ", " + std::to_string(queryShape.GetDim(0)) + "]")
                                                  .c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseAttrs(gert::TilingContext* context, const string& opName)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* quantMode = attrs->GetAttrPointer<int64_t>(QUANT_MODE_IDX);
    OP_CHECK_IF(quantMode == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "quant_mode"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*quantMode != 0,
                OP_LOGE_FOR_INVALID_VALUE(opName, "quant_mode", std::to_string(*quantMode).c_str(), "0"),
                return ge::GRAPH_FAILED);
    const int64_t* maxSeqlenQ = attrs->GetAttrPointer<int64_t>(MAX_SEQLEN_Q);
    OP_CHECK_IF(maxSeqlenQ != nullptr && (IsTnd(context) ? (*maxSeqlenQ != -1 && *maxSeqlenQ <= 0) : *maxSeqlenQ != -1),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "max_seqlen_q", std::to_string(*maxSeqlenQ).c_str(),
                                                      "Expected -1, or a positive maximum sequence length for TND"),
                return ge ::GRAPH_FAILED);
    const int64_t* maxSeqlenKV = attrs->GetAttrPointer<int64_t>(MAX_SEQLEN_KV);
    OP_CHECK_IF(
        maxSeqlenKV != nullptr && (IsTnd(context) ? (*maxSeqlenKV != -1 && *maxSeqlenKV <= 0) : *maxSeqlenKV != -1),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "max_seqlen_kv", std::to_string(*maxSeqlenKV).c_str(),
                                              "Expected -1, or a positive maximum sequence length for TND"),
        return ge::GRAPH_FAILED);
    const int64_t* maskMode = attrs->GetAttrPointer<int64_t>(MASK_MODE);
    int64_t maskModeValue = (maskMode != nullptr) ? *maskMode : 0;
    OP_CHECK_IF(maskModeValue != 0 && maskModeValue != 3 && maskModeValue != 4,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "mask_mode", std::to_string(maskModeValue).c_str(),
                                                      "Supported values are 0, 3 and 4"),
                return ge::GRAPH_FAILED);
    const int64_t* winLeft = attrs->GetAttrPointer<int64_t>(WIN_LEFT);
    const int64_t* winRight = attrs->GetAttrPointer<int64_t>(WIN_RIGHT);
    int64_t winLeftValue = (winLeft != nullptr) ? *winLeft : -1;
    int64_t winRightValue = (winRight != nullptr) ? *winRight : -1;
    if (maskModeValue == 4) {
        // -1表示该方向不限窗, host后续按+inf处理; 其余负值对应的负token场景暂不支持
        OP_CHECK_IF(winLeftValue < -1 || winRightValue < -1,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        opName, "win_left, win_right",
                        ("[" + std::to_string(winLeftValue) + ", " + std::to_string(winRightValue) + "]").c_str(),
                        "mask_mode 4 requires nonnegative window sizes or -1 for unlimited"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(winLeftValue != -1 || winRightValue != -1,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        opName, "win_left, win_right",
                        ("[" + std::to_string(winLeftValue) + ", " + std::to_string(winRightValue) + "]").c_str(),
                        "Both window sizes must be -1 unless mask_mode is 4"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateMainInputShapes(gert::TilingContext* context, const string& opName)
{
    const auto* attrs = context->GetAttrs();
    const char* layoutQ = attrs->GetAttrPointer<char>(LAYOUT_Q);
    const char* layoutKV = attrs->GetAttrPointer<char>(LAYOUT_KV);
    if (layoutQ == nullptr && layoutKV == nullptr) {
        layoutQ = "BSND";
    } else {
        OP_CHECK_IF(layoutQ == nullptr || layoutKV == nullptr || std::string(layoutQ) != layoutKV,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "layout_q, layout_kv",
                                                           (std::string(layoutQ == nullptr ? "null" : layoutQ) + ", " +
                                                            (layoutKV == nullptr ? "null" : layoutKV))
                                                               .c_str(),
                                                           "Layouts must be present and identical"),
                    return ge::GRAPH_FAILED);
    }
    const std::string layout(layoutQ);
    OP_CHECK_IF(
        layout != "BSND" && layout != "BNSD" && layout != "TND",
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "layout_q", layoutQ, "Supported layouts are BSND, BNSD and TND"),
        return ge::GRAPH_FAILED);

    const size_t expectedRank = layout == "TND" ? 3 : 4;
    const size_t headAxis = layout == "BSND" ? 2 : 1;
    const char* inputNames[MAIN_INPUT_COUNT] = {"q", "k", "v", "dout", "attn_out"};
    const gert::StorageShape* inputShapes[MAIN_INPUT_COUNT] = {};
    for (int64_t idx = 0; idx < MAIN_INPUT_COUNT; ++idx) {
        inputShapes[idx] = context->GetInputShape(idx);
        OP_CHECK_IF(inputShapes[idx] == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, inputNames[idx]),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            inputShapes[idx]->GetStorageShape().GetDimNum() != expectedRank,
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName, inputNames[idx],
                                         std::to_string(inputShapes[idx]->GetStorageShape().GetDimNum()).c_str(),
                                         std::to_string(expectedRank).c_str()),
            return ge::GRAPH_FAILED);
    }

    const int64_t n1 = inputShapes[QUERY_IDX]->GetStorageShape().GetDim(headAxis);
    const int64_t n2 = inputShapes[KEY_IDX]->GetStorageShape().GetDim(headAxis);
    OP_CHECK_IF(n2 <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "k", Ops::Base::ToString(inputShapes[KEY_IDX]->GetStorageShape()).c_str(),
                    "Key head count must be positive"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        n1 != n2,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "q, k",
                                               (Ops::Base::ToString(inputShapes[QUERY_IDX]->GetStorageShape()) + ", " +
                                                Ops::Base::ToString(inputShapes[KEY_IDX]->GetStorageShape()))
                                                   .c_str(),
                                               "Query and key head counts must match"),
        return ge::GRAPH_FAILED);
    for (int64_t idx = 0; idx < MAIN_INPUT_COUNT; ++idx) {
        const auto& shape = inputShapes[idx]->GetStorageShape();
        int64_t elementCount = 1;
        for (size_t axis = 0; axis < expectedRank; ++axis) {
            OP_CHECK_IF(shape.GetDim(axis) <= 0,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, inputNames[idx], Ops::Base::ToString(shape).c_str(),
                            ("Dimension " + std::to_string(axis) + " must be positive").c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(elementCount > std::numeric_limits<int64_t>::max() / shape.GetDim(axis),
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName, inputNames[idx], Ops::Base::ToString(shape).c_str(),
                            "The tensor element count must fit INT64 for tiling address calculations"),
                        return ge::GRAPH_FAILED);
            elementCount *= shape.GetDim(axis);
        }
        OP_CHECK_IF(shape.GetDim(expectedRank - 1) != SUPPORTED_HEAD_DIM,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, inputNames[idx], Ops::Base::ToString(shape).c_str(),
                                                          "quant_mode=0 requires head dimension D=128"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateSequsedInput(gert::TilingContext* context, const string& opName, int64_t inputIdx,
                                            int64_t batchSize)
{
    const char* inputName = inputIdx == SEQUSED_Q ? "seqused_q" : "seqused_kv";
    auto desc = context->GetOptionalInputDesc(inputIdx);
    if (desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    auto shape = context->GetOptionalInputShape(inputIdx);
    OP_CHECK_IF(shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, inputName), return ge::GRAPH_FAILED);
    OP_CHECK_IF(desc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(opName, inputName,
                                          ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(), "INT32"),
                return ge::GRAPH_FAILED);
    const auto& storageShape = shape->GetStorageShape();
    OP_CHECK_IF(storageShape.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, inputName, std::to_string(storageShape.GetDimNum()).c_str(), "1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(storageShape.GetDim(0) != batchSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, inputName, Ops::Base::ToString(storageShape).c_str(),
                    ("Expected one sequence length per batch, B=" + std::to_string(batchSize)).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateRequiredInputs(gert::TilingContext* context, const string& opName)
{
    auto queryDesc = context->GetInputDesc(QUERY_IDX);
    auto keyDesc = context->GetInputDesc(KEY_IDX);
    auto valueDesc = context->GetInputDesc(VALUE_IDX);
    auto doDesc = context->GetInputDesc(DO_IDX);
    auto attnOutDesc = context->GetInputDesc(ATTN_OUT_IDX);
    auto qDescaleDesc = context->GetInputDesc(Q_DESCALE_IDX);
    auto kDescaleDesc = context->GetInputDesc(K_DESCALE_IDX);
    auto vDescaleDesc = context->GetInputDesc(V_DESCALE_IDX);
    auto doDescaleDesc = context->GetInputDesc(DO_DESCALE_IDX);
    auto pScaleDesc = context->GetInputDesc(P_SCALE_IDX);
    auto dsScaleDesc = context->GetInputDesc(DS_SCALE_IDX);
    auto softmaxLseDesc = context->GetInputDesc(SOFTMAX_LSE);
    auto cuSeqlensQDesc = context->GetOptionalInputDesc(CU_SEQLENS_Q);
    auto cuSeqlensKVDesc = context->GetOptionalInputDesc(CU_SEQLENS_KV);
    auto sequsedQDesc = context->GetOptionalInputDesc(SEQUSED_Q);
    auto sequsedKVDesc = context->GetOptionalInputDesc(SEQUSED_KV);
    auto sinksDesc = context->GetOptionalInputDesc(SINKS);
    auto metadataDesc = context->GetOptionalInputDesc(METADATA);

    auto dqDesc = context->GetOutputDesc(DQ_IDX);
    auto dkDesc = context->GetOutputDesc(DK_IDX);
    auto dvDesc = context->GetOutputDesc(DV_IDX);
    auto dsinkDesc = context->GetOutputDesc(DSINK_IDX);

    OP_CHECK_IF(queryDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "q"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "k"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(valueDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "v"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(doDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dout"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(attnOutDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attn_out"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qDescaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "q_descale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(kDescaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "k_descale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(vDescaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "v_descale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(doDescaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "do_descale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(pScaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "p_scale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dsScaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "ds_scale"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxLseDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_lse"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        queryDesc->GetDataType() != ge::DT_HIFLOAT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "q", ge::TypeUtils::DataTypeToSerialString(queryDesc->GetDataType()).c_str(), "Expected HIFLOAT8"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        keyDesc->GetDataType() != ge::DT_HIFLOAT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "k", ge::TypeUtils::DataTypeToSerialString(keyDesc->GetDataType()).c_str(), "Expected HIFLOAT8"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        valueDesc->GetDataType() != ge::DT_HIFLOAT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "v", ge::TypeUtils::DataTypeToSerialString(valueDesc->GetDataType()).c_str(), "Expected HIFLOAT8"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        doDesc->GetDataType() != ge::DT_HIFLOAT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "dout", ge::TypeUtils::DataTypeToSerialString(doDesc->GetDataType()).c_str(), "Expected HIFLOAT8"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxLseDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, "softmax_lse", ge::TypeUtils::DataTypeToSerialString(softmaxLseDesc->GetDataType()).c_str(),
                    "Expected FLOAT32"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(attnOutDesc->GetDataType() != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, "attn_out", ge::TypeUtils::DataTypeToSerialString(attnOutDesc->GetDataType()).c_str(),
                    "Expected BF16"),
                return ge::GRAPH_FAILED);
    if (ValidateMainInputShapes(context, opName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(!IsTnd(context) && cuSeqlensQDesc != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "cu_seqlens_q", "Only supported with TND layout"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsTnd(context) && cuSeqlensKVDesc != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "cu_seqlens_kv", "Only supported with TND layout"),
                return ge::GRAPH_FAILED);
    if (IsTnd(context) && ValidateTnd(context, opName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // sequsedQ/sequsedKV describe the effective prefix of each padded or packed batch segment.
    // 具体的 varlen 分核由 quant_flash_attn_metadata 算子在 device 侧计算后经 metadata 下发。
    if (sequsedQDesc != nullptr || sequsedKVDesc != nullptr) {
        auto queryShape = context->GetInputShape(QUERY_IDX);
        OP_CHECK_IF(queryShape == nullptr || queryShape->GetStorageShape().GetDimNum() != (IsTnd(context) ? 3 : 4),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName, "q", "seqused requires query rank matching TND or padded layout"),
                    return ge::GRAPH_FAILED);
        const int64_t batchSize = IsTnd(context) ?
                                      context->GetOptionalInputShape(CU_SEQLENS_Q)->GetStorageShape().GetDim(0) - 1 :
                                      queryShape->GetStorageShape().GetDim(0);
        if (ValidateSequsedInput(context, opName, SEQUSED_Q, batchSize) != ge::GRAPH_SUCCESS ||
            ValidateSequsedInput(context, opName, SEQUSED_KV, batchSize) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    OP_CHECK_IF(sinksDesc != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "sinks", "This input is not supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);
    auto metadataShape = context->GetOptionalInputShape(METADATA);
    OP_CHECK_IF(metadataShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "metadata"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataDesc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, "metadata", ge::TypeUtils::DataTypeToSerialString(metadataDesc->GetDataType()).c_str(),
                    "Expected int32"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(metadataShape->GetStorageShape().GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "metadata",
                                             std::to_string(metadataShape->GetStorageShape().GetDimNum()).c_str(), "2"),
                return ge::GRAPH_FAILED);
    // TND/sparse seqused 预留 17+10B（TND line swizzle）；dense padded seqused 为 17+3B。
    int64_t requiredMetadataRowSize = 16;
    if (IsTnd(context)) {
        auto cuSeqlensQ = context->GetOptionalInputShape(CU_SEQLENS_Q);
        OP_CHECK_IF(cuSeqlensQ == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens_q"), return ge::GRAPH_FAILED);
        requiredMetadataRowSize = 17 + 10 * (cuSeqlensQ->GetStorageShape().GetDim(0) - 1);
    } else if (sequsedQDesc != nullptr || sequsedKVDesc != nullptr) {
        const int64_t batchSize = context->GetInputShape(QUERY_IDX)->GetStorageShape().GetDim(0);
        const auto maskMode = context->GetAttrs()->GetAttrPointer<int64_t>(MASK_MODE);
        const bool isSparse = maskMode != nullptr && (*maskMode == 3 || *maskMode == 4);
        // Header, batch prefix (B + 1), and two dense or eight sparse B-arrays.
        requiredMetadataRowSize = 17 + (isSparse ? 10 : 3) * batchSize;
    }
    OP_CHECK_IF(metadataShape->GetStorageShape().GetDim(0) != 2 ||
                    metadataShape->GetStorageShape().GetDim(1) < requiredMetadataRowSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, "metadata", Ops::Base::ToString(metadataShape->GetStorageShape()).c_str(),
                    ("Expected [2, row size >= " + std::to_string(requiredMetadataRowSize) + "]").c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dqDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dq"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dkDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dk"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dvDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dv"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dsinkDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "dsink"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dqDesc->GetDataType() != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "dq", ge::TypeUtils::DataTypeToSerialString(dqDesc->GetDataType()).c_str(), "Expected BF16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dkDesc->GetDataType() != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "dk", ge::TypeUtils::DataTypeToSerialString(dkDesc->GetDataType()).c_str(), "Expected BF16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dvDesc->GetDataType() != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "dv", ge::TypeUtils::DataTypeToSerialString(dvDesc->GetDataType()).c_str(), "Expected BF16"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingQuantFlashAttnGrad(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    context->SetBlockDim(blockDim);

    auto opName = context->GetNodeName();
    if (ParseAttrs(context, opName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateRequiredInputs(context, opName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return Ops::Transformer::OpTiling::TilingRegistryArch::GetInstance().DoTilingImpl(context);
}

ASCENDC_EXTERN_C ge::graphStatus TilingParseForQuantFlashAttnGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(
        context == nullptr,
        OP_LOGE(context, "The op [QuantFlashAttentionScoreGrad] received bad params, the reason is: [context is null]"),
        return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfoPtr == nullptr,
        OP_LOGE(context,
                "The op [QuantFlashAttentionScoreGrad] received bad params, the reason is: [platformInfoPtr is null]"),
        return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<QuantFlashAttnGradCompileInfo>();
    OP_CHECK_IF(
        compileInfoPtr == nullptr,
        OP_LOGE(context,
                "The op [QuantFlashAttentionScoreGrad] received bad params, the reason is: [compileInfoPtr is null]"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2CacheSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(QuantFlashAttnGrad)
    .Tiling(TilingQuantFlashAttnGrad)
    .TilingParse<QuantFlashAttnGradCompileInfo>(TilingParseForQuantFlashAttnGrad); // 向框架注册入口函数

} // namespace optiling
