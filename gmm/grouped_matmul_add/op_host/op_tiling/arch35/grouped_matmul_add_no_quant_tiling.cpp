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
 * \file grouped_matmul_add_no_quant_tiling.cpp
 * \brief
 */
#include "grouped_matmul_add_no_quant_tiling.h"
#include "gmm/common/op_host/log_format_util.h"
#include "../../../op_kernel/arch35/grouped_matmul_add_tiling_key.h"

namespace optiling {

bool GroupedMatmulAddNoQuantTiling::SetTiling(gert::TilingContext* context)
{
    auto compileInfoPtr = context->GetCompileInfo<GMMCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "compileInfoPtr is nullptr."), return false);
    usedCoreNum_ = compileInfoPtr->aicNum;
    OP_CHECK_IF(!Init(context), OP_LOGE(context->GetNodeName(), "Init failed"), return false);
    OP_CHECK_IF(!CalMatMulTiling(context, compileInfoPtr),
                OP_LOGE(context->GetNodeName(), "calculate matmul-tiling failed"), return false);
    enableUbAdd_ = CanUseUbAdd(compileInfoPtr, context);
    // UB Add need split tail block; g==1 already split tail when calc tiling
    if (enableUbAdd_ && groupNum_ > 1U) {
        CalcTailBasicBlock(compileInfoPtr);
    }
    SetGMMTiling();
    SetMatMulTiling();
    SetTilingKey(context);
    OP_CHECK_IF(!SaveTilingData(context, tilingData_), OP_LOGE(context->GetNodeName(), "set custom param failed"),
                return false);
    PrintTilingResult(context);
    return true;
}

bool GroupedMatmulAddNoQuantTiling::Init(const gert::TilingContext* context)
{
    OP_CHECK_IF(!GetAttrs(context), OP_LOGE(context->GetNodeName(), "Unable to calculate matmul-tiling"), return false);

    auto xTensor = context->GetDynamicInputTensor(INDEX_X, 0);
    OP_CHECK_IF(xTensor == nullptr, OP_LOGE(context->GetNodeName(), "xTensor is nullptr."), return false);
    gert::Shape xShape = xTensor->GetStorageShape();
    xDimNum_ = static_cast<uint32_t>(xShape.GetDimNum());
    for (uint32_t i = 0; i < xDimNum_; i++) {
        OP_LOGI(context->GetNodeName(), "x DIM[%u] is %lu", i, static_cast<uint64_t>(xShape.GetDim(i)));
    }
    auto wTensor = context->GetDynamicInputTensor(INDEX_WEIGHT, 0);
    OP_CHECK_IF(wTensor == nullptr, OP_LOGE(context->GetNodeName(), "wTensor is nullptr."), return false);
    gert::Shape wShape = wTensor->GetOriginShape();
    uint32_t wDimNum = static_cast<uint32_t>(wShape.GetDimNum());
    for (uint32_t i = 0; i < xDimNum_; i++) {
        OP_LOGI(context->GetNodeName(), "w DIM[%u] is %lu", i, static_cast<uint64_t>(wShape.GetDim(i)));
    }
    OP_CHECK_IF(wDimNum != MIN_DIM || xDimNum_ != MIN_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "x, weight",
                    Ops::Transformer::Gmm::FormatString("%u, %u", xDimNum_, wDimNum).c_str(),
                    Ops::Transformer::Gmm::FormatString("The shape dims of %s must be %d", "x, weight", 2).c_str()),
                return false);
    xKDim_ = transposeX_ ? 0U : xDimNum_ - 1U;
    weightNDim_ = transposeWeight_ ? wDimNum - DIM_TWO : wDimNum - DIM_ONE;

    OP_CHECK_IF(context->GetDynamicInputTensor(INDEX_WEIGHT, 1) != nullptr ||
                    context->GetDynamicInputTensor(INDEX_X, 1) != nullptr,
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    context->GetNodeName(), "x, weight", "",
                    Ops::Transformer::Gmm::FormatString("The tensor nums of %s must be %s", "x, weight", "1").c_str()),
                return false);
    if (groupType_ == SPLIT_K) {
        OP_CHECK_IF(!SplitKSingleXSingleWeightSingleY(context, xShape, wShape),
                    OP_LOGE(context->GetNodeName(), "GMM parse tensor shape by group type failed."), return false);
        OP_CHECK_IF(!CheckMKN(context), OP_LOGE(context->GetNodeName(), "GMM CheckMKN failed."), return false);
        return true;
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
        context->GetNodeName(), "groupType", Ops::Transformer::Gmm::FormatString("%d", groupType_).c_str(),
        Ops::Transformer::Gmm::FormatString("The value of %s must be in %s", "groupType", "{2}").c_str());
    return false;
}

bool GroupedMatmulAddNoQuantTiling::GetAttrs(const gert::TilingContext* context)
{
    auto attr = context->GetAttrs();
    OP_CHECK_IF(attr == nullptr, OP_LOGE(context->GetNodeName(), "attr is nullptr."),
                return false); // check attr is not null
    const bool* transposeWeightPtr = attr->GetAttrPointer<bool>(ATTR_IDX_TRANS_W);
    const bool* transposeXPtr = attr->GetAttrPointer<bool>(ATTR_IDX_TRANS_X);
    const int32_t* groupTypePtr = attr->GetAttrPointer<int32_t>(ATTR_IDX_GROUPTYPE);
    const uint32_t* groupListTypePtr = attr->GetAttrPointer<uint32_t>(ATTR_IDX_GROUP_LIST_TYPE);
    transposeWeight_ = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;
    transposeX_ = transposeXPtr != nullptr ? *transposeXPtr : false;
    groupType_ = groupTypePtr != nullptr ? *groupTypePtr : SPLIT_K;
    groupListType_ = groupListTypePtr != nullptr ? *groupListTypePtr : 0;
    OP_CHECK_IF(groupType_ != SPLIT_K || !transposeX_ || transposeWeight_,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "groupType, transposeX, transposeWeight",
                    Ops::Transformer::Gmm::FormatString("%d, %s, %s", groupType_, transposeX_ ? "TRUE" : "FALSE",
                                                        transposeWeight_ ? "TRUE" : "FALSE")
                        .c_str(),
                    Ops::Transformer::Gmm::FormatString(
                        "The value of %s must be %s, the value of %s must be %s, the value of %s must be %s",
                        "groupType", "2", "transposeX", "TRUE", "transposeWeight", "FALSE")
                        .c_str()),
                return false);

    auto xDesc = context->GetDynamicInputDesc(INDEX_X, 0);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context->GetNodeName(), "xDesc is nullptr."), return false);
    xDType_ = xDesc->GetDataType();
    auto xFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetStorageFormat()));

    auto w0Desc = context->GetDynamicInputDesc(INDEX_WEIGHT, 0);
    OP_CHECK_IF(w0Desc == nullptr, OP_LOGE(context->GetNodeName(), "w0Desc is nullptr."), return false);
    weightDtype_ = w0Desc->GetDataType();
    auto yDesc = context->GetOutputDesc(0);
    OP_CHECK_IF(yDesc == nullptr, OP_LOGE(context->GetNodeName(), "yDesc is nullptr."), return false);
    yDType_ = yDesc->GetDataType();
    auto wFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(w0Desc->GetStorageFormat()));
    OP_CHECK_IF(xFormat != ge::FORMAT_ND || wFormat != ge::Format::FORMAT_ND,
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                    context->GetNodeName(), "x, weight",
                    Ops::Transformer::Gmm::FormatString("%s, %s", (xFormat != ge::FORMAT_ND) ? "not ND" : "ND",
                                                        (wFormat != ge::Format::FORMAT_ND) ? "not ND" : "ND")
                        .c_str(),
                    Ops::Transformer::Gmm::FormatString("The formats of %s must be %s", "x, weight", "ND").c_str()),
                return false);
    return true;
}

bool GroupedMatmulAddNoQuantTiling::CalMatMulTiling(const gert::TilingContext* context,
                                                    const GMMCompileInfo* compileInfoPtr)
{
    OP_CHECK_IF(groupNum_ < 1U || groupNum_ > MAX_TENSOR,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "groupNum", Ops::Transformer::Gmm::FormatString("%u", groupNum_).c_str(),
                    Ops::Transformer::Gmm::FormatString("The value of %s must be within the range [%d, %d]", "groupNum",
                                                        1, 1024)
                        .c_str()),
                return false);
    OP_CHECK_IF(!CalSplitKBasicBlockTiling(context, compileInfoPtr),
                OP_LOGE(context->GetNodeName(), "Unable to calculate SplitKBasicBlockTiling."), return false);
    // k分组 s-s-s：与 m分组共用 GroupedNoQuantTilingBase::SetDisableL2Cache（L2 总量/128B 对齐准入），
    // 使能 weight 双页表后经 tiling data 下发 kernel
    SetDisableL2Cache(context, compileInfoPtr);
    mL1_ = baseM_;
    nL1_ = baseN_;
    dbL0C_ = 1UL;
    return true;
}

bool GroupedMatmulAddNoQuantTiling::CanUseUbAdd(const GMMCompileInfo* compileInfoPtr, gert::TilingContext* context)
{
    const uint32_t expectedAivRatio =
        (compileInfoPtr->npuArch == NpuArch::DAV_9201 || compileInfoPtr->npuArch == NpuArch::DAV_9202) ? 1U : 2U;
    if (compileInfoPtr->aicNum == 0U || compileInfoPtr->aivNum != expectedAivRatio * compileInfoPtr->aicNum) {
        return false;
    }
    // k_avg ∈ [2048,16384]
    constexpr uint64_t ubAddMinAvgGroupK = 2048UL;
    constexpr uint64_t ubAddMaxAvgGroupK = 16384UL;
    if (groupNum_ > 0UL && (k_ < ubAddMinAvgGroupK * groupNum_ || k_ > ubAddMaxAvgGroupK * groupNum_)) {
        return false;
    }
    if (m_ == 0UL || n_ == 0UL || baseM_ == 0UL || baseN_ == 0UL) {
        return false;
    }
    if (m_ % baseM_ != 0UL || n_ % baseN_ != 0UL || baseM_ != BASE_M_DEFAULT || baseN_ != BASE_N_DEFAULT) {
        return false;
    }
    // when m×n < 3.5M return atomic
    constexpr uint64_t ubAddMinMn = 7UL * 512UL * 1024UL;
    if (m_ * n_ < ubAddMinMn) {
        return false;
    }
    uint64_t ubBytes = (CeilDiv(baseM_, DB_SIZE) + addChunkRows) * baseN_ * sizeof(float);
    if (compileInfoPtr->npuArch == NpuArch::DAV_9201 || compileInfoPtr->npuArch == NpuArch::DAV_9202) {
        ubBytes = (baseM_ + addChunkRows) * baseN_ * sizeof(float);
    }
    return ubBytes <= compileInfoPtr->ubSize;
}

void GroupedMatmulAddNoQuantTiling::SetGMMTiling()
{
    tilingData_.gmmAddParams.groupNum = groupNum_;
    tilingData_.gmmAddParams.groupListType = groupListType_;
    tilingData_.gmmAddParams.mTailCnt = static_cast<uint32_t>(mTailCnt_);
    tilingData_.gmmAddParams.nTailCnt = static_cast<uint32_t>(nTailCnt_);
    tilingData_.gmmAddParams.weightNoL2Cache = weightNoL2Cache_ ? 1U : 0U;
    tilingData_.gmmAddParams.addChunkRows = enableUbAdd_ ? static_cast<uint32_t>(addChunkRows) : 0U;
}

void GroupedMatmulAddNoQuantTiling::SetMatMulTiling()
{
    FillMmTilingData(tilingData_.mmTilingData);
}

void GroupedMatmulAddNoQuantTiling::SetTilingKey(gert::TilingContext* context) const
{
    const uint64_t kernelType = enableUbAdd_ ? GMM_ADD_UB_ADD : GMM_ADD_SPLIT_K_ATOMIC;
    ASCENDC_TPL_SEL_PARAM(context, kernelType);
    OP_LOGI(context->GetNodeName(), "GMM Tiling key: useUbAdd %u, tilingkey: %lu", enableUbAdd_ ? 1U : 0U,
            context->GetTilingKey());
}

void GroupedMatmulAddNoQuantTiling::PrintTilingResult(const gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "GMM Tiling result: groupNum: %u, groupListType: %u, mTailCnt: %u, nTailCnt: %u",
            tilingData_.gmmAddParams.groupNum, tilingData_.gmmAddParams.groupListType,
            tilingData_.gmmAddParams.mTailCnt, tilingData_.gmmAddParams.nTailCnt);

    OP_LOGI(context->GetNodeName(), "GMM Tiling result: weightNoL2Cache: %u", tilingData_.gmmAddParams.weightNoL2Cache);

    OP_LOGI(context->GetNodeName(),
            "GMM MatMul Tiling result: M: %d, N: %d, Ka: %d, mL1: %d, nL1: %d, kL1: %d, baseM: %d, baseN: %d,"
            " baseK: %d, stepKa: %d, stepKb: %d, dbL0C: %d",
            tilingData_.mmTilingData.M, tilingData_.mmTilingData.N, tilingData_.mmTilingData.Ka,
            tilingData_.mmTilingData.mL1, tilingData_.mmTilingData.nL1, tilingData_.mmTilingData.kL1,
            tilingData_.mmTilingData.baseM, tilingData_.mmTilingData.baseN, tilingData_.mmTilingData.baseK,
            tilingData_.mmTilingData.stepKa, tilingData_.mmTilingData.stepKb, tilingData_.mmTilingData.dbL0C);
}

} // namespace optiling
