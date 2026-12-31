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
 * \file qfa_dropout_checker.cpp
 * \brief Checker for dropout parameter group (dropout_p/seed/offset)
 */

#include <cmath>
#include <string>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "err/ops_err.h"
#include "../qfa_tiling_info.h"
#include "../quant_flash_attn_tiling_utils.h"
#include "qfa_dropout_checker.h"

namespace optiling {
namespace quant_flash_attn {
namespace {

std::string GetOpName(const QfaTilingInfo& qfaInfo)
{
    return qfaInfo.opName == nullptr ? std::string() : std::string(qfaInfo.opName);
}

} // namespace

bool DropoutChecker::IsRngTensorPresent(const QfaOptionalParaInfo& param)
{
    // l0op 层会将未传入的 optional 输入替换为空占位 tensor(非 nullptr 但 shapeSize==0)，
    // 需同时检查 tensor/desc/shape 三者并排除零元素占位。
    return param.tensor != nullptr && param.desc != nullptr && param.shape != nullptr &&
           param.shape->GetStorageShape().GetShapeSize() != 0;
}

ge::graphStatus DropoutChecker::CheckRngTensor(const QfaTilingInfo& qfaInfo, const QfaOptionalParaInfo& param,
                                               const std::string& name) const
{
    if (!IsRngTensorPresent(param)) {
        return ge::GRAPH_SUCCESS;
    }
    if (param.desc->GetDataType() != ge::DT_UINT64) {
        // 使用结构化参数校验上报，确保用户可以看到参数级诊断信息
        OP_LOGE_FOR_INVALID_DTYPE(GetOpName(qfaInfo), name,
                                  ge::TypeUtils::DataTypeToSerialString(param.desc->GetDataType()), "UINT64");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (CheckFormatSupport(param.desc, name) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_PARAM_INVALID;
    }
    // 形状统一从 context 获取(qfa_tiling_info_parser 同款规则, 不用 tensor 反查)
    const gert::Shape& shape = param.shape->GetStorageShape();
    if (shape.GetDimNum() != 1U || shape.GetDim(0) != 1) {
        // 使用结构化参数校验上报，标明实际 shape 与期望 (1,)
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(GetOpName(qfaInfo), name, ToString(shape),
                                              name + " must have shape (1,)");
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DropoutChecker::CheckSinglePara(const QfaTilingInfo& qfaInfo)
{
    // 单参数校验: 统一使用 parser 解析后的 dropoutP(未传属性时归一为 0)
    const float dropoutP = qfaInfo.dropoutP;
    if (!std::isfinite(dropoutP) || dropoutP < 0.0f || dropoutP >= 1.0f) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(qfaInfo), DROPOUT_P_NAME, std::to_string(dropoutP).c_str(),
                                              "dropout_p must be a finite value in [0, 1)");
        return ge::GRAPH_PARAM_INVALID;
    }

    if (CheckRngTensor(qfaInfo, qfaInfo.opParamInfo.seed, SEED_NAME) != ge::GRAPH_SUCCESS ||
        CheckRngTensor(qfaInfo, qfaInfo.opParamInfo.offset, OFFSET_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DropoutChecker::CheckParaExistence(const QfaTilingInfo& qfaInfo)
{
    // 存在性校验(文档): seed/offset 为可选参数，dropout_p 为 0 时不允许传入
    if (qfaInfo.hasDrop) {
        return ge::GRAPH_SUCCESS;
    }
    if (IsRngTensorPresent(qfaInfo.opParamInfo.seed)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(qfaInfo), SEED_NAME, "provided",
                                              "seed must be absent when dropout_p is 0");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (IsRngTensorPresent(qfaInfo.opParamInfo.offset)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(qfaInfo), OFFSET_NAME, "provided",
                                              "offset must be absent when dropout_p is 0");
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DropoutChecker::CheckFeature(const QfaTilingInfo& qfaInfo)
{
    // 特性交叉校验(文档): 仅 Ascend 950 系列产品 HIF8 (quant_mode=0) 且非分页 KV 场景支持
    // Ascend 960DT 等其他产品未实现 Dropout，传入时必须显式拦截。
    if (!qfaInfo.hasDrop) {
        return ge::GRAPH_SUCCESS;
    }
    if (qfaInfo.npuArch != NpuArch::DAV_3510) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(qfaInfo), DROPOUT_P_NAME,
                                              std::to_string(qfaInfo.dropoutP).c_str(),
                                              "dropout is only supported on Ascend 950PR/Ascend 950DT; "
                                              "it is not supported on Ascend 960DT");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (qfaInfo.quantMode != QfaQuantMode::A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            GetOpName(qfaInfo), QUANT_MODE_NAME, std::to_string(static_cast<uint32_t>(qfaInfo.quantMode)).c_str(),
            "When dropout_p > 0, quant_mode must be 0 (A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32)");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (qfaInfo.pageAttentionFlag) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(qfaInfo), LAYOUT_KV_NAME,
                                              QfaLayoutToSerialString(qfaInfo.kvLayout),
                                              "dropout does not support paged KV cache (PA_BBND/PA_BNBD/PA_NZ)");
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace quant_flash_attn
} // namespace optiling
