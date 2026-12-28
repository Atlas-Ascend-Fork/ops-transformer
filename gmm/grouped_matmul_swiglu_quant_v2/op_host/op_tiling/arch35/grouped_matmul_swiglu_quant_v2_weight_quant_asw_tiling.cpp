/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "platform/platform_infos_def.h"
#include <cmath>
#include <cstring>
#include "common/include/op_host/op_const_def_transformer.h"
#include "common/include/err/ops_err.h"
#include "op_host/tiling_templates_registry.h"
#include "grouped_matmul_swiglu_quant_v2_weight_quant_asw_tiling.h"
#include "../grouped_matmul_swiglu_quant_v2_tiling.h"
#include "../../../op_kernel/arch35/weight_quant_asw/grouped_matmul_swiglu_quant_v2_weight_quant_asw_tiling_key.h"
#include "../../../../grouped_matmul/op_host/grouped_matmul_host_util.h"

namespace optiling {
using namespace Ops::Transformer::OpTiling;
using namespace GroupedMatmulSwigluQuantV2Tiling;

namespace {
constexpr uint64_t KB_UNIT = 1024;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint64_t STEP_K_4 = 4;
constexpr int64_t MX_GROUP_SIZE = 64;
constexpr int64_t SWIGLU_SPLIT_FACTOR = 2;
} // namespace

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::GetShapeAttrsInfo()
{
    const auto* compileInfoPtr = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "CompileInfo is null."), return ge::GRAPH_FAILED);
    compileInfoPtr_ = compileInfoPtr;
    OP_LOGI(context_, "Compile info: npuArch(%u) aicNum(%u) aivNum(%u) ubSize(%lu) l0cSize(%lu).",
            static_cast<uint32_t>(compileInfoPtr_->npuArch_), compileInfoPtr_->aicNum_, compileInfoPtr_->aivNum_,
            compileInfoPtr_->ubSize_, compileInfoPtr_->l0CSize_);
    const auto status = ValidateWeightQuantAsw(*context_, inputParams_, static_cast<NpuArch>(compileInfoPtr_->npuArch_),
                                               sizeof(tilingData_));
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    const auto* attrs = context_->GetAttrs();
    const auto* mode = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_SWIGLU_MODE);
    tilingData_.swigluParams = {};
    if (mode == nullptr || *mode == 0) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(*mode != 2,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "swigluMode", std::to_string(*mode),
                                                      "HIFLOAT4 V3 supports mode 2"),
                return ge::GRAPH_FAILED);
    const auto* weight = context_->GetDynamicInputDesc(WEIGHT_INDEX, 0);
    OP_CHECK_IF(compileInfoPtr_->npuArch_ != static_cast<int32_t>(NpuArch::DAV_9201) ||
                    weight->GetDataType() != Ops::Transformer::DT_HIFLOAT4,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "weight",
                                                         "ASW mode 2 requires HIFLOAT4 on DAV_9201"),
                return ge::GRAPH_FAILED);
    auto& params = tilingData_.swigluParams;
    const auto* clamp = attrs->GetAttrPointer<float>(ATTR_INDEX_CLAMP_LIMIT);
    const auto* alpha = attrs->GetAttrPointer<float>(ATTR_INDEX_GLU_ALPHA);
    const auto* bias = attrs->GetAttrPointer<float>(ATTR_INDEX_GLU_BIAS);
    const auto* round = attrs->GetAttrPointer<char>(ATTR_INDEX_ROUND_MODE);
    const auto* alg = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_SCALE_ALG);
    const auto* dst = attrs->GetAttrPointer<float>(ATTR_INDEX_DST_TYPE_MAX);
    OP_CHECK_IF(clamp == nullptr || !std::isfinite(*clamp) || *clamp <= 0.0F,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "clampLimit",
                                                         "must be a finite positive float"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(alpha == nullptr || !std::isfinite(*alpha),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "gluAlpha", "must be a finite float"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(bias == nullptr || !std::isfinite(*bias),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "gluBias", "must be a finite float"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(round == nullptr || std::strcmp(round, "rint") != 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "roundMode", "must be rint"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(alg == nullptr || *alg != 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "scaleAlg", "HIFLOAT4 supports 0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dst == nullptr || !std::isfinite(*dst) || *dst != 0.0F,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dstTypeMax", "must be 0.0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOutputDesc(Y_INDEX)->GetFormat().GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y", "must use ND format"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOutputDesc(Y_SCALE_INDEX)->GetFormat().GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "yScale", "must use ND format"),
                return ge::GRAPH_FAILED);
    const auto* y = context_->GetOutputShape(Y_INDEX);
    const auto* ys = context_->GetOutputShape(Y_SCALE_INDEX);
    OP_CHECK_IF(context_->GetOutputDesc(Y_INDEX)->GetDataType() != ge::DT_FLOAT8_E4M3FN,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y", "must be FLOAT8_E4M3FN"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOutputDesc(Y_SCALE_INDEX)->GetDataType() != ge::DT_FLOAT8_E8M0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "yScale", "must be FLOAT8_E8M0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(y == nullptr || y->GetOriginShape() != gert::Shape({inputParams_.mSize, inputParams_.nSize / 2}),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y", "must have shape (M,N/2)"),
                return ge::GRAPH_FAILED);
    const int64_t scaleN = GroupedMatmul::CeilDiv(inputParams_.nSize / SWIGLU_SPLIT_FACTOR, MX_GROUP_SIZE);
    OP_CHECK_IF(ys == nullptr || ys->GetOriginShape() != gert::Shape({inputParams_.mSize, scaleN, 2}),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "yScale",
                                                         "must have shape (M,ceil(N/128),2)"),
                return ge::GRAPH_FAILED);
    params.swigluMode = *mode;
    params.clampLimit = *clamp;
    params.gluAlpha = *alpha;
    params.gluBias = *bias;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::GetPlatformInfo()
{
    // GetShapeAttrsInfo在GetPlatformInfo之前调用，但需要用到npuarch，compileInfoPtr_获取提到GetShapeAttrsInfo中
    // 此处仅保留AIC/AIV核数校验
    OP_CHECK_IF(!CheckWeightQuantAswCoreNum(static_cast<NpuArch>(compileInfoPtr_->npuArch_), compileInfoPtr_->aicNum_,
                                            compileInfoPtr_->aivNum_),
                OP_LOGE(context_, "Invalid core number ratio."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupedMatmulSwigluQuantV2WeightQuantASWTiling::IsCapable()
{
    return true;
}

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::DoOpTiling()
{
    tilingData_.gmmWeightQuantAswParam.groupListType = static_cast<uint8_t>(inputParams_.groupListType);
    tilingData_.gmmWeightQuantAswParam.isMultiTensorWeight = static_cast<uint8_t>(inputParams_.isSingleMultiSingle);
    tilingData_.gmmWeightQuantAswParam.groupNum = static_cast<uint32_t>(inputParams_.groupNum);
    tilingData_.gmmWeightQuantAswParam.l0cSize = static_cast<uint32_t>(compileInfoPtr_->l0CSize_ / KB_UNIT);

    OP_LOGD(context_, "DoOpTiling: groupNum=%u, groupListType=%u, l0cSize=%u.",
            tilingData_.gmmWeightQuantAswParam.groupNum,
            static_cast<uint32_t>(tilingData_.gmmWeightQuantAswParam.groupListType),
            tilingData_.gmmWeightQuantAswParam.l0cSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::DoLibApiTiling()
{
    tilingData_.mmTilingData.M = static_cast<uint32_t>(inputParams_.mSize);
    tilingData_.mmTilingData.N = static_cast<uint32_t>(inputParams_.nSize);
    tilingData_.mmTilingData.Ka = static_cast<uint32_t>(inputParams_.kSize);
    tilingData_.mmTilingData.Kb = static_cast<uint32_t>(inputParams_.kSize);
    tilingData_.mmTilingData.usedCoreNum = compileInfoPtr_->aicNum_;
    tilingData_.mmTilingData.baseM = BASIC_BLOCK_SIZE_256;
    tilingData_.mmTilingData.baseN = BASIC_BLOCK_SIZE_256;
    tilingData_.mmTilingData.baseK = BASIC_BLOCK_SIZE_128;
    tilingData_.mmTilingData.stepKa = STEP_K_4;
    tilingData_.mmTilingData.stepKb = STEP_K_4;
    tilingData_.mmTilingData.isBias = 0;
    OP_LOGD(context_,
            "DoLibApiTiling: M=%d, N=%d, Ka=%d, Kb=%d, usedCoreNum=%d, baseM=%d, baseN=%d, baseK=%d, stepKa=%d, "
            "stepKb=%d, isBias=%d.",
            tilingData_.mmTilingData.M, tilingData_.mmTilingData.N, tilingData_.mmTilingData.Ka,
            tilingData_.mmTilingData.Kb, tilingData_.mmTilingData.usedCoreNum, tilingData_.mmTilingData.baseM,
            tilingData_.mmTilingData.baseN, tilingData_.mmTilingData.baseK, tilingData_.mmTilingData.stepKa,
            tilingData_.mmTilingData.stepKb, tilingData_.mmTilingData.isBias);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(context_, "workspaces is nullptr."), return ge::GRAPH_FAILED);
    workspaces[0] = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2WeightQuantASWTiling::PostTiling()
{
    context_->SetBlockDim(compileInfoPtr_->aicNum_);
    context_->SetScheduleMode(1);
    auto* rawTiling = context_->GetRawTilingData();
    OP_CHECK_IF(rawTiling == nullptr, OP_LOGE(context_, "RawTilingData is nullptr."), return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(), &tilingData_, sizeof(tilingData_));
    if (ret != EOK) {
        OP_LOGE(context_, "memcpy_s failed, ret = %d.", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(sizeof(tilingData_));
    OP_LOGD(context_, "PostTiling: blockDim=%u, tilingSize=%zu.", compileInfoPtr_->aicNum_, sizeof(tilingData_));
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedMatmulSwigluQuantV2WeightQuantASWTiling::GetTilingKey() const
{
    constexpr uint64_t bTrans = GMM_SWIGLU_QUANT_TRANS;
    constexpr uint64_t aTrans = GMM_SWIGLU_QUANT_NO_TRANS;
    return GET_TPL_TILING_KEY(bTrans, aTrans);
}

void GroupedMatmulSwigluQuantV2WeightQuantASWTiling::Reset()
{
    tilingData_ = GMMSQArch35Tiling::GMMSQWeightQuantAswTilingData();
    auto* rawTiling = context_->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr) {
        return;
    }
    OP_CHECK_IF(memset_s(rawTiling->GetData(), rawTiling->GetCapacity(), 0, rawTiling->GetCapacity()) != EOK,
                OP_LOGE(context_, "Fail to clear tiling data."), return);
}
} // namespace optiling
