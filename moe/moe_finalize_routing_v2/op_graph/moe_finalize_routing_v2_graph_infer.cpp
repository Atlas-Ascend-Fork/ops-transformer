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
 * \file moe_finalize_routing_v2_graph_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "common/include/op_host/op_const_def_transformer.h"

using namespace ge;
namespace ops {

static constexpr size_t INDEX_IN_EXPANDED_X = 0;
static constexpr size_t INDEX_IN_EXPANDED_ROW_IDX = 1;
static constexpr size_t INDEX_IN_SKIP1 = 2;
static constexpr size_t INDEX_IN_SKIP2 = 3;
static constexpr size_t INDEX_IN_BIAS = 4;
static constexpr size_t INDEX_IN_SCALES = 5;
static constexpr size_t INDEX_IN_EXPERT_IDX = 6;
static constexpr size_t INDEX_IN_X = 7;
static constexpr size_t INDEX_IN_V = 10;
static constexpr size_t INDEX_IN_EXPANDED_X_SCALE = 11;
static constexpr size_t INDEX_OUT = 0;

static inline bool IsMx8Type(const DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}

static inline bool IsValidType(const DataType dtype)
{
    // Covers only the non-quantized expanded_x and its auxiliary inputs. Quantized inputs (MXFP4 / MXFP8 / HIFLOAT4)
    // are identified separately by isQuantized and must not be allowed here; otherwise a non-quantized expanded_x
    // with FP8 or HIFLOAT4 auxiliary inputs would be accepted by mistake.
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

static bool CheckOptionalAuxDtype(const gert::InferDataTypeContext* context, size_t index, const char* name,
                                  DataType expectedQuantDtype, bool isQuantized)
{
    const auto dtype = context->GetOptionalInputDataType(index);
    OP_CHECK_IF(dtype != ge::DT_UNDEFINED && (isQuantized ? dtype != expectedQuantDtype : !IsValidType(dtype)),
                OP_LOGE_FOR_INVALID_DTYPE(
                    context->GetNodeName(), name, Ops::Base::ToString(dtype).c_str(),
                    isQuantized ? Ops::Base::ToString(expectedQuantDtype).c_str() : "FLOAT, FLOAT16 or BF16"),
                return false);
    return true;
}

// Checks the dtypes of the auxiliary inputs and, for quantized inputs, of the dequantization scale.
static bool CheckAuxDtypes(const gert::InferDataTypeContext* context, bool isQuantized, bool isHif4)
{
    // Auxiliary inputs of quantized inputs have fixed dtypes: x1 / x2 / bias are BF16; the routing weights scales
    // are BF16 for HIFLOAT4 and FLOAT for MXFP4 / MXFP8.
    constexpr DataType kQuantAuxDtype = ge::DT_BF16;
    const DataType routingWeightDtype = isHif4 ? kQuantAuxDtype : ge::DT_FLOAT;
    if (!CheckOptionalAuxDtype(context, INDEX_IN_SKIP1, "skip1", kQuantAuxDtype, isQuantized) ||
        !CheckOptionalAuxDtype(context, INDEX_IN_SKIP2, "skip2", kQuantAuxDtype, isQuantized) ||
        !CheckOptionalAuxDtype(context, INDEX_IN_BIAS, "bias", kQuantAuxDtype, isQuantized) ||
        !CheckOptionalAuxDtype(context, INDEX_IN_SCALES, "scales", routingWeightDtype, isQuantized)) {
        return false;
    }
    if (!isQuantized) {
        return true;
    }
    // Dtype of the dequantization scale: FLOAT for HIFLOAT4, FLOAT8_E8M0 for MXFP4 / MXFP8.
    const DataType expectedScaleDtype = isHif4 ? ge::DT_FLOAT : ge::DT_FLOAT8_E8M0;
    const auto scaleDtype = context->GetOptionalInputDataType(INDEX_IN_EXPANDED_X_SCALE);
    OP_CHECK_IF(
        scaleDtype != expectedScaleDtype,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "expanded_x_scale", Ops::Base::ToString(scaleDtype).c_str(),
                                  Ops::Base::ToString(expectedScaleDtype).c_str()),
        return false);
    return true;
}

static ge::graphStatus InferDataTypeMoeFinalizeRoutingV2(gert::InferDataTypeContext* context)
{
    const DataType expandedXDtype = context->GetInputDataType(INDEX_IN_EXPANDED_X);
    const bool isMx4 = expandedXDtype == ge::DT_FLOAT4_E2M1;
    const bool isMx8 = IsMx8Type(expandedXDtype);
    const bool isHif4 = expandedXDtype == Ops::Transformer::DT_HIFLOAT4;
    // Quantized inputs (MXFP4 / MXFP8 / HIFLOAT4): the dequantization scale is passed in expanded_x_scale, the
    // auxiliary inputs have fixed dtypes, special experts are not supported, and the output is always BF16.
    const bool isQuantized = isMx4 || isMx8 || isHif4;
    OP_LOGD(context->GetNodeName(), "Begin to do MoeFinalizeRoutingV2InferDataType.");
    OP_CHECK_IF(
        !isQuantized && !IsValidType(expandedXDtype),
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "expanded_x", Ops::Base::ToString(expandedXDtype).c_str(),
                                  "FLOAT, FLOAT16, BFLOAT16, HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN or FLOAT8_E5M2"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(context->GetInputDataType(INDEX_IN_EXPANDED_ROW_IDX) != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(
                    context->GetNodeName(), "expanded_row_idx",
                    Ops::Base::ToString(context->GetInputDataType(INDEX_IN_EXPANDED_ROW_IDX)).c_str(), "INT32"),
                return ge::GRAPH_FAILED);

    if (!CheckAuxDtypes(context, isQuantized, isHif4)) {
        return ge::GRAPH_FAILED;
    }

    const auto parameterDtype = context->GetOptionalInputDataType(INDEX_IN_EXPERT_IDX);
    OP_CHECK_IF(parameterDtype != ge::DT_UNDEFINED && parameterDtype != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "expert_idx",
                                          Ops::Base::ToString(parameterDtype).c_str(), "INT32"),
                return ge::GRAPH_FAILED);

    if (isQuantized) {
        for (size_t i = INDEX_IN_X; i <= INDEX_IN_V; ++i) {
            OP_CHECK_IF(context->GetOptionalInputDataType(i) != ge::DT_UNDEFINED,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            context->GetNodeName(), "x, alpha1, alpha2, v",
                            "MXFP4, MXFP8 and HIFLOAT4 require empty special expert inputs."),
                        return ge::GRAPH_FAILED);
        }
    }
    // The host does not infer a generic output dtype from the input type and offers no out_dtype attribute:
    // quantized inputs always produce BF16, and non-quantized inputs produce the dtype of expanded_x.
    if (isQuantized) {
        context->SetOutputDataType(INDEX_OUT, ge::DT_BF16);
    } else {
        context->SetOutputDataType(INDEX_OUT, expandedXDtype);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MoeFinalizeRoutingV2).InferDataType(InferDataTypeMoeFinalizeRoutingV2);
} // namespace ops
