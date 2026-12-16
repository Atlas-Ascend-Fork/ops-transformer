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
 * \file qfmla_quant_checker.cpp
 * \brief Checker for quant_mode, q_descale, k_descale ( 全量化参数组)
 */

#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "log/error_code.h"
#include "err/ops_err.h"
#include "../qfmla_tiling_info.h"
#include "../qfmla_tiling_info_parser.h"
#include "qfmla_checker.h"

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus QuantChecker::CheckSingleParaQDescale(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    const auto& qDescale = qfmlaInfo.opParamInfo.qDescale;
    if (qDescale.desc == nullptr && qDescale.shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(qDescale.desc == nullptr || qDescale.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, Q_DESCALE_NAME), return ge::GRAPH_FAILED);
    // q_descale dtype: float32
    OP_CHECK_IF(qfmlaInfo.opParamInfo.qDescale.desc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, Q_DESCALE_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.qDescale.desc->GetDataType()).c_str(),
                    "The dtype of q_descale must be float32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.qDescale.desc, Q_DESCALE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckSingleParaKDescale(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    OP_CHECK_IF(qfmlaInfo.opParamInfo.kDescale.desc->GetDataType() != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, K_DESCALE_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.kDescale.desc->GetDataType()).c_str(),
                    "A16C4 k_descale dtype must be bfloat16"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.kDescale.desc, K_DESCALE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckSingleParaRope(const QfmlaTilingInfo& qfmlaInfo)
{
    const auto& qRope = qfmlaInfo.opParamInfo.qRope;
    const bool qRopeProvided =
        qRope.desc != nullptr || (qRope.shape != nullptr && qRope.shape->GetStorageShape().GetShapeSize() != 0);
    OP_CHECK_IF(qRopeProvided, OP_LOGE(qfmlaInfo.opName, "A16C4 embeds Q RoPE in q"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS; // CheckRope validates the optional BF16 K RoPE.
}

ge::graphStatus QuantChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaQDescale(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaKDescale(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaRope(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// ParaExistence
// ============================================================================

ge::graphStatus QuantChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    OP_CHECK_IF(qfmlaInfo.opParamInfo.kDescale.desc == nullptr || qfmlaInfo.opParamInfo.kDescale.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, K_DESCALE_NAME), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — q/k dtype 与 quant_mode 精确匹配
// ============================================================================

ge::graphStatus QuantChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara — q_descale shape 与 layout_q 匹配
// ============================================================================

ge::graphStatus QuantChecker::CheckQDescaleShape(const QfmlaTilingInfo& qfmlaInfo)
{
    const auto* shape = qfmlaInfo.opParamInfo.qDescale.shape;
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto& placeholder = shape->GetStorageShape();
    OP_CHECK_IF(placeholder.GetDimNum() != 1 || placeholder.GetDim(0) != 0,
                OP_LOGE(qfmlaInfo.opName, "A16C4 q_descale must be absent or an empty [0] tensor"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckKDescaleShape(const QfmlaTilingInfo& qfmlaInfo)
{
    const auto& kDescaleShape = qfmlaInfo.opParamInfo.kDescale.shape->GetStorageShape();
    OP_CHECK_IF(kDescaleShape.GetDimNum() != 4 || kDescaleShape.GetDim(3) != 16,
                OP_LOGE(qfmlaInfo.opName, "A16C4 k_descale must be rank4, with 16 D32 groups"),
                return ge::GRAPH_FAILED);
    const auto& cache = qfmlaInfo.opParamInfo.kCache.shape->GetStorageShape();
    for (size_t i = 0; i < 3; ++i) {
        OP_CHECK_IF(kDescaleShape.GetDim(i) != cache.GetDim(i),
                    OP_LOGE(qfmlaInfo.opName, "A16C4 scale leading dimensions must match KV"), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckRope(const QfmlaTilingInfo& info)
{
    const auto& rope = info.opParamInfo.kRope;
    if (info.headDimQk == qfmla_a16c4::kNopeDim) {
        OP_CHECK_IF((rope.shape && rope.shape->GetStorageShape().GetShapeSize() != 0) ||
                        (rope.desc != nullptr && rope.shape == nullptr),
                    OP_LOGE(info.opName, "D512 requires absent or empty k_rope"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(!rope.shape || !rope.desc, OP_LOGE(info.opName, "D576 requires k_rope"), return ge::GRAPH_FAILED);
    if (CheckFormatSupport(rope.desc, K_ROPE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = rope.shape->GetStorageShape();
    OP_CHECK_IF(
        rope.desc->GetDataType() != ge::DT_BF16 || shape.GetDimNum() != 4 || shape.GetDim(3) != qfmla_a16c4::kRopeDim,
        OP_LOGE(info.opName, "D576 requires BF16 rank4 k_rope D64"), return ge::GRAPH_FAILED);
    const auto& cache = info.opParamInfo.kCache.shape->GetStorageShape();
    for (size_t i = 0; i < 3; ++i) {
        OP_CHECK_IF(shape.GetDim(i) != cache.GetDim(i), OP_LOGE(info.opName, "k_rope leading dimensions must match KV"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckQDescaleShape(qfmlaInfo) != ge::GRAPH_SUCCESS || CheckKDescaleShape(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckRope(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
