/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_v2_basic_tiling.cpp
 * \brief
 */

#include <alog_pub.h>
#include <climits>
#include <cmath>
#include "grouped_matmul_swiglu_quant_tensor_api_tiling_common.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_type.h"
#include "register/op_impl_registry.h"
#include "grouped_matmul_swiglu_quant_v2_basic_tiling.h"
#include "../../../op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tiling_key.h"
using namespace Ops::Transformer::OpTiling;
using namespace GroupedMatmulSwigluQuantParamsV2;
using namespace optiling::GmmConstant;
namespace optiling {
namespace {
constexpr int64_t INVALID_MXFP4_WEIGHT_DIM = 1;
constexpr uint64_t V3_FP4_SHORT_K_MAX = 2048UL;
constexpr uint64_t V3_FP4_WIDE_N_MIN = 4096UL;
constexpr uint64_t V3_FP4_WIDE_BASE_M = 128UL;
constexpr uint64_t V3_FP4_WIDE_BASE_N = 256UL;
constexpr size_t MIN_X_ORIGIN_SHAPE_DIM = 2;
constexpr size_t MIN_WEIGHT_ORIGIN_SHAPE_DIM = 2;
constexpr size_t MX_MULTI_WEIGHT_SCALE_DIM = 3;
constexpr size_t PERTOKEN_WEIGHT_ORIGIN_DIM = 3;
constexpr size_t PERTOKEN_WEIGHT_NZ_STORAGE_DIM = 5;
constexpr int64_t NZ_INNER_SIZE = 16;
constexpr int64_t B8_NZ_C0_SIZE = 32;
constexpr int64_t B4_NZ_C0_SIZE = 64;
constexpr uint64_t MXFP_BASEK_FACTOR = 64UL;
constexpr size_t WEIGHT_ORIGIN_LAST_DIM_OFFSET = 1;
constexpr size_t WEIGHT_ORIGIN_LAST_SECOND_DIM_OFFSET = 2;
constexpr size_t MXFP4_ND_N_ALIGN = 4; // MXFP4、ND场景下，N需要4对齐

size_t GetDynamicInputCount(gert::TilingContext* context, size_t inputIndex)
{
    size_t count = 0;
    while (context->GetDynamicInputShape(inputIndex, count) != nullptr) {
        ++count;
    }
    return count;
}
constexpr uint64_t CGMCT_MAX_BASE_M = 128;
constexpr size_t X_K_DIM = 1;
constexpr size_t OUTPUT_N_DIM = 1;
constexpr size_t SCALE_K_GROUP_DIM = 1;
constexpr size_t SCALE_STORAGE_PAIR_DIM = 2;
constexpr size_t BATCHED_MATRIX_ROW_DIM = 1;
constexpr size_t BATCHED_MATRIX_COLUMN_DIM = 2;
constexpr size_t SCALE_PAIR_DIM = 3;
constexpr size_t NZ_K0_DIM = 3;
constexpr size_t NZ_C0_DIM = 4;
constexpr int64_t V3_MX_GROUP_SIZE = 64;
constexpr int64_t V3_MX_SCALE_PAIR = 2;
constexpr int64_t V3_MXFP8_N_ALIGN = 64;
constexpr uint64_t V3_MAX_BASE_N = 256;
constexpr int64_t V3_NZ_C0_SIZE_B8 = 32;
constexpr int64_t V3_NZ_K0_SIZE = 16;
constexpr int64_t V3_SWIGLU_SPLIT = 2;
// This iteration intentionally exposes only the mode-2 SwiGLU formula.
constexpr int64_t V3_SWIGLU_MODE = 2;
constexpr uint8_t V3_SCALE_ALG_OCP = 0;
constexpr uint8_t V3_SCALE_ALG_CUBLAS = 1;
constexpr float V3_DEFAULT_DST_TYPE_MAX = 0.0F;
constexpr char V3_DEFAULT_ROUND_MODE[] = "rint";
constexpr int64_t V3_MAX_GROUP_NUM = 1024;
constexpr size_t V3_SINGLE_TENSOR_COUNT = 1;
constexpr size_t V3_X_DIM_NUM = 2;
constexpr size_t V3_X_SCALE_DIM_NUM = 3;
constexpr size_t V3_WEIGHT_VIEW_DIM_NUM = 3;
constexpr size_t V3_WEIGHT_STORAGE_DIM_NUM = 5;
constexpr size_t V3_WEIGHT_SCALE_DIM_NUM = 4;
constexpr size_t V3_GROUP_LIST_DIM_NUM = 1;
constexpr size_t V3_OUTPUT_DIM_NUM = 2;
constexpr size_t V3_OUTPUT_SCALE_DIM_NUM = 3;

template <typename T>
bool ReadV3Attr(const gert::TilingContext* context, const gert::RuntimeAttrs* attrs, uint32_t index, T& value)
{
    const auto* ptr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<T>(index);
    OP_CHECK_IF(ptr == nullptr, OP_LOGE(context->GetNodeName(), "Required V3 attribute at index %u is null.", index),
                return false);
    value = *ptr;
    return true;
}

bool IsDenseFormat(ge::Format format)
{
    return format == ge::FORMAT_ND || format == ge::FORMAT_NCL || format == ge::FORMAT_NCHW;
}
} // namespace

void GroupedMatmulSwigluQuantV2Tiling950::Reset()
{
    ResetState();
}

void GroupedMatmulSwigluQuantV2Tiling950::ResetState()
{
    auto* rawTilingData = context_ == nullptr ? nullptr : context_->GetRawTilingData();
    tilingData_.SetDataPtr(rawTilingData == nullptr ? nullptr : rawTilingData->GetData());
    isMxWeightNzMultiTensor_ = false;
    swigluParams_ = {};
    tensorApiTilingData_ = {};
    aivNum_ = 0;
    useTensorApi_ = false;
    useV3Path_ = false;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    const auto* attrs = context_->GetAttrs();
    const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    const auto* mode =
        attrs == nullptr || compileInfo == nullptr ||
                (compileInfo->npuArch_ != static_cast<int32_t>(NpuArch::DAV_3510) &&
                 compileInfo->npuArch_ != static_cast<int32_t>(NpuArch::DAV_9201)) ?
            nullptr :
            attrs->GetAttrPointer<int64_t>(activation_ ? GroupedMatmulActivationParams::ATTR_INDEX_SWIGLU_MODE :
                                                         GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_SWIGLU_MODE);
    swigluParams_.swigluMode = mode == nullptr ? 0 : *mode;
    // The independent activation IR uses the direct BF16 path for mode 0/2.
    // Legacy V2 mode 0 remains on its original quantized-output tiling path.
    useV3Path_ = activation_ || swigluParams_.swigluMode == V3_SWIGLU_MODE;
    return GroupedQmmTiling::GetShapeAttrsInfo();
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeAttrsPertoken()
{
    auto attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* groupListTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUP_LIST_TYPE); // 通路保证非负数
        inputParams_.groupListType = groupListTypePtr != nullptr ? *groupListTypePtr : inputParams_.groupListType;
        OP_CHECK_IF(!(inputParams_.groupListType == 0 || inputParams_.groupListType == 1),
                    OP_LOGE_FOR_INVALID_VALUE(inputParams_.opType, "groupListType",
                                              std::to_string(inputParams_.groupListType), "0 or 1"),
                    return false);
    }
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "attrs", "nullptr", "attrs cannot be nullptr"),
        return false);
    const bool* transposeWeightPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANS_W);
    inputParams_.transB = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;
    const int64_t* dequantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_MODE);
    OP_CHECK_IF(dequantModePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "dequant_mode", "nullptr",
                                                      "dequantModePtr cannot be nullptr"),
                return false);
    const int64_t* quantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_MODE);
    OP_CHECK_IF(quantModePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "quant_mode", "nullptr",
                                                      "quantModePtr cannot be nullptr"),
                return false);
    const int64_t* dequantDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_DTYPE);
    OP_CHECK_IF(dequantDtypePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "dequant_dtype", "nullptr",
                                                      "dequantDtypePtr cannot be nullptr"),
                return false);
    ge::DataType dequantDtype = static_cast<ge::DataType>(*dequantDtypePtr);
    const int64_t* quantDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_DTYPE);
    OP_CHECK_IF(quantDtypePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "quant_dtype", "nullptr",
                                                      "quantDtypePtr cannot be nullptr"),
                return false);
    ge::DataType quantDtype = static_cast<ge::DataType>(*quantDtypePtr);
    // gmm quant tiling need groupType to calculate L1 tiling
    inputParams_.groupType = SPLIT_M;
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeAttrs()
{
    if (activation_) {
        return AnalyzeActivationAttrs();
    }
    if (IsSplitSwigluMode()) {
        return AnalyzeV3Attrs();
    }
    if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        return AnalyzeAttrsPertoken();
    }
    auto attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* groupListTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUP_LIST_TYPE); // 通路保证非负数
        inputParams_.groupListType = groupListTypePtr != nullptr ? *groupListTypePtr : inputParams_.groupListType;
        OP_CHECK_IF(!(inputParams_.groupListType == 0 || inputParams_.groupListType == 1),
                    OP_LOGE_FOR_INVALID_VALUE(inputParams_.opType, "groupListType",
                                              std::to_string(inputParams_.groupListType), "0 or 1"),
                    return false);
    }
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "attrs", "nullptr", "attrs cannot be nullptr"),
        return false);
    return ValidateAttrsCommon();
}

bool GroupedMatmulSwigluQuantV2Tiling950::ValidateAttrsCommon()
{
    auto attrs = context_->GetAttrs();
    const bool* transposeWeightPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANS_W);
    inputParams_.transB = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;
    const int64_t* dequantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_MODE);
    OP_CHECK_IF(dequantModePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "dequant_mode", "nullptr",
                                                      "dequantModePtr cannot be nullptr"),
                return false);
    OP_CHECK_IF(*dequantModePtr != MXQuantMode,
                OP_LOGE_FOR_INVALID_VALUE(inputParams_.opType, "dequant_mode", std::to_string(*dequantModePtr),
                                          "MXQuantMode(2)"),
                return false);
    const int64_t* quantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_MODE);
    OP_CHECK_IF(quantModePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "quant_mode", "nullptr",
                                                      "quantModePtr cannot be nullptr"),
                return false);
    OP_CHECK_IF(
        *quantModePtr != MXQuantMode,
        OP_LOGE_FOR_INVALID_VALUE(inputParams_.opType, "quant_mode", std::to_string(*quantModePtr), "MXQuantMode(2)"),
        return false);
    const int64_t* dequantDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_DTYPE);
    OP_CHECK_IF(dequantDtypePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "dequant_dtype", "nullptr",
                                                      "dequantDtypePtr cannot be nullptr"),
                return false);
    // Check the full-width V3 attribute before converting to the enum. An
    // out-of-range int64 value must not truncate to DT_FLOAT.
    OP_CHECK_IF(IsSplitSwigluMode() && *dequantDtypePtr != static_cast<int64_t>(ge::DT_FLOAT),
                OP_LOGE(context_->GetNodeName(), "V3 dequant_dtype must be DT_FLOAT, but got %ld.", *dequantDtypePtr),
                return false);
    ge::DataType dequantDtype = static_cast<ge::DataType>(*dequantDtypePtr);
    OP_CHECK_IF(dequantDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_VALUE(inputParams_.opType, "dequant_dtype",
                                          ge::TypeUtils::DataTypeToSerialString(dequantDtype), "DT_FLOAT"),
                return false);
    const int64_t* quantDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_DTYPE);
    OP_CHECK_IF(quantDtypePtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "quant_dtype", "nullptr",
                                                      "quantDtypePtr cannot be nullptr"),
                return false);
    // gmm quant tiling need groupType to calculate L1 tiling
    inputParams_.groupType = SPLIT_M;
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::LoadDescsAndDtypes()
{
    auto xDesc = context_->GetInputDesc(X_INDEX);
    OP_CHECK_IF(xDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "x", "nullptr", "xDesc cannot be nullptr"),
                return false);
    inputParams_.aDtype = xDesc->GetDataType();
    auto wDesc = context_->GetInputDesc(WEIGHT_INDEX);
    OP_CHECK_IF(
        wDesc == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight", "nullptr", "wDesc cannot be nullptr"),
        return false);
    inputParams_.bDtype = wDesc->GetDataType();
    auto scaleDesc = context_->GetDynamicInputDesc(SCALE_INDEX, 0);
    OP_CHECK_IF(
        scaleDesc == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "scale", "nullptr", "scaleDesc cannot be nullptr"),
        return false);
    inputParams_.scaleDtype = scaleDesc->GetDataType();
    auto pertokenScaleDesc = context_->GetOptionalInputDesc(PER_TOKEN_SCALE_INDEX);
    inputParams_.perTokenScaleDtype =
        pertokenScaleDesc != nullptr ? pertokenScaleDesc->GetDataType() : inputParams_.perTokenScaleDtype;
    auto outDesc = context_->GetOutputDesc(Y_DATA_INDEX);
    OP_CHECK_IF(outDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "y", "nullptr", "outDesc cannot be nullptr"),
                return false);
    inputParams_.outDataDtype = outDesc->GetDataType();
    if (activation_) {
        inputParams_.outScaleDtype = ge::DT_FLOAT8_E8M0; // Shared tiling payload; no output scale tensor.
        return true;
    }
    auto outScaleDesc = context_->GetOutputDesc(Y_SCALE_INDEX);
    OP_CHECK_IF(outScaleDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "out_scale", "nullptr",
                                                      "outScaleDesc cannot be nullptr"),
                return false);
    inputParams_.outScaleDtype = outScaleDesc->GetDataType();
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckWeightNzDtype(const gert::Shape& xShape, const gert::Shape& wShape,
                                                             ge::Format weightFormat)
{
    OP_CHECK_IF(!((inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN && inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN) ||
                  ((inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2) &&
                   (inputParams_.bDtype == ge::DT_FLOAT4_E2M1 || inputParams_.bDtype == ge::DT_FLOAT4_E1M2))),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    inputParams_.opType, "x, weight",
                    ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                 ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                    "when the format of weight is FRACTAL_NZ, the dtypes of x and weight must both be "
                    "FLOAT8_E4M3FN or both be FLOAT4 (E2M1 or E1M2)"),
                return false);
    if (IsMxFp4WeightNz() && !CheckMxFp4WeightNzShape(xShape, wShape)) {
        return false;
    }
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeDtype()
{
    if (IsSplitSwigluMode()) {
        return AnalyzeV3Dtype();
    }
    if (!LoadDescsAndDtypes()) {
        return false;
    }
    auto x1ScaleStorageShape = context_->GetInputShape(PER_TOKEN_SCALE_INDEX);
    OP_CHECK_IF(x1ScaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "per_token_scale", "nullptr",
                                                      "xScaleStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& xScaleShape = x1ScaleStorageShape->GetOriginShape();
    auto scaleStorageShape = context_->GetDynamicInputShape(SCALE_INDEX, 0);
    OP_CHECK_IF(scaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "scale", "nullptr",
                                                      "scaleStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& wScaleShape = scaleStorageShape->GetStorageShape();
    auto xStorageShape = context_->GetInputShape(X_INDEX);
    OP_CHECK_IF(
        xStorageShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "x", "nullptr", "xStorageShape cannot be nullptr"),
        return false);
    const gert::Shape& xShape = xStorageShape->GetOriginShape();
    auto wStorageShape = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    OP_CHECK_IF(wStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight", "nullptr",
                                                      "wStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& wShape = wStorageShape->GetOriginShape();
    return ValidateDtypeAndQuantParams(xShape, wShape, wScaleShape, xScaleShape);
}

bool GroupedMatmulSwigluQuantV2Tiling950::ValidateDtypeAndQuantParams(const gert::Shape& xShape,
                                                                      const gert::Shape& wShape,
                                                                      const gert::Shape& wScaleShape,
                                                                      const gert::Shape& xScaleShape)
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "attrs", "nullptr", "attrs cannot be nullptr"),
        return false);
    const bool* transposeWeightPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANS_W);
    inputParams_.transB = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;
    OP_CHECK_IF(!SetMKN(xShape, wShape), OP_LOGE(inputParams_.opName, "SetMKN failed."), return false);
    OP_CHECK_IF(!SetQuantModeForGMMSwigluQuant(wScaleShape, xScaleShape),
                OP_LOGE(inputParams_.opName, "SetQuantModeForGMMSwigluQuant failed."), return false);
    auto wDesc = context_->GetInputDesc(WEIGHT_INDEX);
    auto weightFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(wDesc->GetFormat().GetStorageFormat()));
    inputParams_.bFormat = weightFormat;
    if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        return CheckDtypePertoken();
    }
    if (weightFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_CHECK_IF(!CheckWeightNzDtype(xShape, wShape, weightFormat),
                    OP_LOGE(inputParams_.opName, "CheckWeightNzDtype failed."), return false);
    }
    OP_CHECK_IF(!CheckWeightNdDtype(), OP_LOGE(context_->GetNodeName(), "CheckWeightNdDtype failed."), return false);
    const int64_t* quantDtypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_DTYPE);
    if (quantDtypePtr != nullptr) {
        ge::DataType quantDtype = static_cast<ge::DataType>(*quantDtypePtr);
        OP_CHECK_IF(!CheckQuantDtypeByFormat(quantDtype, weightFormat),
                    OP_LOGE(context_->GetNodeName(), "CheckQuantDtypeByFormat failed."), return false);
    }
    return CheckDtype();
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckQuantDtypeByFormat(ge::DataType quantDtype, ge::Format weightFormat)
{
    if (IsMxFp4WeightNz()) {
        // 仅 NZ+MXFP4 场景：支持 FLOAT4_E1M2
        OP_CHECK_IF(std::find(quantDtypeMxFp4NzSupportList.begin(), quantDtypeMxFp4NzSupportList.end(), quantDtype) ==
                        quantDtypeMxFp4NzSupportList.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opType, "quant_dtype", ge::TypeUtils::DataTypeToSerialString(quantDtype),
                        "when x and weight are FLOAT4 and weight is NZ, quant_dtype must be in "
                        "{FLOAT8_E4M3, FLOAT4_E2M1, FLOAT4_E1M2}"),
                    return false);
    } else {
        // 其他所有场景（ND/FP8等）：不支持 FLOAT4_E1M2
        OP_CHECK_IF(std::find(quantDtypeSupportList.begin(), quantDtypeSupportList.end(), quantDtype) ==
                        quantDtypeSupportList.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opType, "quant_dtype", ge::TypeUtils::DataTypeToSerialString(quantDtype),
                        "quant_dtype must be in {FLOAT8_E4M3, FLOAT8_E5M2, FLOAT4_E2M1}"),
                    return false);
    }
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsFp4(ge::DataType dtype) const
{
    return dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsFp8(ge::DataType dtype) const
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsFp4Input() const
{
    return IsFp4(inputParams_.aDtype) && IsFp4(inputParams_.bDtype);
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsMxFp4WeightNz() const
{
    return IsFp4Input() && inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsMxFp8WeightNz() const
{
    return IsMXFp8Input() && inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsMxWeightNzMultiTensor(const gert::Shape& wShape) const
{
    return wShape.GetDimNum() == MIN_WEIGHT_ORIGIN_SHAPE_DIM && inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckMxFp4WeightNzShape(const gert::Shape& xShape,
                                                                  const gert::Shape& wShape) const
{
    OP_CHECK_IF(xShape.GetDimNum() < MIN_X_ORIGIN_SHAPE_DIM || wShape.GetDimNum() < MIN_WEIGHT_ORIGIN_SHAPE_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    inputParams_.opType, "x, weight",
                    ListToString(std::to_string(xShape.GetDimNum()), std::to_string(wShape.GetDimNum())),
                    "when x and weight are FLOAT4 and weight is NZ, dim num of x must be at least 2 and dim num of "
                    "weight must be at least 3"),
                return false);

    int64_t weightLastSecondDim = wShape.GetDim(wShape.GetDimNum() - WEIGHT_ORIGIN_LAST_SECOND_DIM_OFFSET);
    int64_t weightLastDim = wShape.GetDim(wShape.GetDimNum() - WEIGHT_ORIGIN_LAST_DIM_OFFSET);
    OP_CHECK_IF(weightLastSecondDim == INVALID_MXFP4_WEIGHT_DIM || weightLastDim == INVALID_MXFP4_WEIGHT_DIM,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    inputParams_.opType, "weight", ShapeToString(wShape),
                    "when x and weight are FLOAT4 and weight is NZ, the last two dimensions of weight can not be 1"),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckWeightNdDtype()
{
    OP_CHECK_IF(inputParams_.bFormat == ge::FORMAT_ND && inputParams_.bDtype == ge::DT_FLOAT4_E1M2,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    inputParams_.opType, "weight", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype),
                    "when the format of weight is ND, the dtype of weight can not be FLOAT4_E1M2"),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsFp8Input()
{
    return IsFp8(inputParams_.aDtype) && IsFp8(inputParams_.bDtype);
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsMXFp8Input() const
{
    return IsFp8(inputParams_.aDtype) && IsFp8(inputParams_.bDtype) && inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckDtype()
{
    // 校验x和weight数据类型一致性：不能一个是fp4，一个是fp8
    bool xIsFp4 = IsFp4(inputParams_.aDtype);
    bool xIsFp8 = IsFp8(inputParams_.aDtype);
    bool weightIsFp4 = IsFp4(inputParams_.bDtype);
    bool weightIsFp8 = IsFp8(inputParams_.bDtype);

    OP_CHECK_IF(
        (xIsFp4 && weightIsFp8) || (xIsFp8 && weightIsFp4),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(inputParams_.opType, "x, weight",
                                               ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                                            ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                                               "the dtypes of x and weight must both be FLOAT8 or FLOAT4"),
        return false);
    OP_CHECK_IF(
        !(IsFp4Input() || IsFp8Input()),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(inputParams_.opType, "x, weight",
                                               ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                                            ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                                               "the dtypes of x and weight must be within the range FLOAT8 or FLOAT4"),
        return false);
    OP_CHECK_IF(inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 || inputParams_.perTokenScaleDtype != ge::DT_FLOAT8_E8M0,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    inputParams_.opType, "scale, per_token_scale",
                    ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype),
                                 ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype)),
                    "the dtypes of scale and per_token_scale must be DT_FLOAT8_E8M0"),
                return false);
    OP_CHECK_IF(
        !(IsFp4(inputParams_.outDataDtype) || IsFp8(inputParams_.outDataDtype)),
        OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "y",
                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype), "FLOAT8 or FLOAT4"),
        return false);
    OP_CHECK_IF(
        inputParams_.outScaleDtype != ge::DT_FLOAT8_E8M0,
        OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "out_scale",
                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.outScaleDtype), "DT_FLOAT8_E8M0"),
        return false);

    OP_CHECK_IF(IsFp8Input() && !IsFp8(inputParams_.outDataDtype),
                OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "y",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype), "FLOAT8"),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::SetQuantModeForGMMSwigluQuant(const gert::Shape& wScaleShape,
                                                                        const gert::Shape& xScaleShape)
{
    auto wScaleDims = wScaleShape.GetDimNum();
    if (IsMicroScaling()) {
        inputParams_.bQuantMode = optiling::QuantMode::MX_PERGROUP_MODE;
        inputParams_.aQuantMode = optiling::QuantMode::MX_PERGROUP_MODE;
        return true;
    }
    if (wScaleDims == PRECHANNEL_WEIGHT_SCALE_DIM &&
        static_cast<uint64_t>(wScaleShape.GetDim(wScaleDims - 1)) == inputParams_.nSize && inputParams_.nSize != 1UL) {
        inputParams_.bQuantMode = optiling::QuantMode::PERCHANNEL_MODE;
    }
    auto xScaleDims = xScaleShape.GetDimNum();
    if (xScaleDims == 1 && xScaleShape[0] == inputParams_.mSize) {
        inputParams_.aQuantMode = optiling::QuantMode::PERTOKEN_MODE;
    }
    if (inputParams_.bQuantMode == optiling::QuantMode::PERCHANNEL_MODE &&
        inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        return true;
    }
    return false;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckDims(const gert::Shape& xShape, const gert::Shape& wShape) const
{
    const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    const bool isV2Mx950 = compileInfo != nullptr && compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_3510) &&
                           !IsSplitSwigluMode() && inputParams_.bQuantMode == optiling::QuantMode::MX_PERGROUP_MODE;
    OP_CHECK_IF((isV2Mx950 || IsSplitSwigluMode()) && inputParams_.kSize == 0 && inputParams_.mSize != 0 &&
                    inputParams_.nSize != 0,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(inputParams_.opType, "x, weight",
                                                       ShapesToString({ShapeToString(xShape), ShapeToString(wShape)}),
                                                       "K must be positive when M and N are both nonzero"),
                return false);
    // The 9201/9202 MX path requires N to be 128-aligned for both ND and NZ weights.
    if (!IsSplitSwigluMode() && compileInfo != nullptr &&
        (compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9201) ||
         compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9202))) {
        OP_CHECK_IF(inputParams_.nSize % GmmConstant::BASIC_BLOCK_SIZE_128 != 0,
                    OP_LOGE(inputParams_.opName, "On 9201/9202, MX N=%ld must be a multiple of 128.",
                            static_cast<long>(inputParams_.nSize)),
                    return false);
    }
    auto aInnerSize = inputParams_.transA ? inputParams_.mSize : inputParams_.kSize;
    auto bInnerSize = inputParams_.transB ? inputParams_.kSize : inputParams_.nSize;
    OP_CHECK_IF(IsFp4Input() && (aInnerSize % B4_DATACOPY_MIN_NUM != 0 || bInnerSize % B4_DATACOPY_MIN_NUM != 0),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    inputParams_.opType, "x, weight", ShapesToString({ShapeToString(xShape), ShapeToString(wShape)}),
                    "when inputs are FLOAT4, inner axis element number must be even"),
                return false);

    // MXFP4场景不支持K=2
    OP_CHECK_IF(IsFp4Input() && inputParams_.kSize == MXFP4_K_MIN_VALUE,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    inputParams_.opType, "x, weight", ShapesToString({ShapeToString(xShape), ShapeToString(wShape)}),
                    "when the dtypes of x and weight are FLOAT4, k value must be greater than 2"),
                return false);
    // MXFP4场景下，当输出类型为FP4时，N需要满足为大于等于4的偶数
    if (IsFp4Input() && IsFp4(inputParams_.outDataDtype)) {
        OP_CHECK_IF((inputParams_.nSize < MXFP4_N_MIN_VALUE &&
                     !((isV2Mx950 || IsSplitSwigluMode()) && inputParams_.nSize == 0)) ||
                        inputParams_.nSize % EVEN_FACTOR != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                          "FLOAT4 requires even N greater than or equal to 4 (N=0 is "
                                                          "also allowed for V2 MX 950 or split SwiGLU)"),
                    return false);
    }
    // MXFP4、NZ场景下，N需满足128对齐。
    if (IsMxFp4WeightNz()) {
        OP_CHECK_IF(
            inputParams_.nSize % GmmConstant::BASIC_BLOCK_SIZE_128 != 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                  "when using the weightNZ format with FP4 data type, n axis "
                                                  "element number of weight must be an integer multiple of 128"),
            return false);
    }
    // MXFP8、NZ场景下，N需满足64对齐。
    if (IsMxFp8WeightNz()) {
        OP_CHECK_IF(inputParams_.nSize % GmmConstant::WEIGHTNZ_64 != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                          "when using the weightNZ format with FP8 data type, n axis "
                                                          "element number of weight must be an integer multiple of 64"),
                    return false);
    }
    // MXFP4、ND场景下，N需满足4对齐。
    if (IsFp4Input()) {
        OP_CHECK_IF(inputParams_.nSize % MXFP4_ND_N_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                          "when using the ND format with FP4 data type, n axis element "
                                                          "number of weight must be an integer multiple of 4"),
                    return false);
    }
    // MXFP8、ND场景下，N需满足2对齐。
    if (IsMXFp8Input()) {
        OP_CHECK_IF(inputParams_.nSize % EVEN_FACTOR != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                          "when using the ND format with FP8 data type, n axis element "
                                                          "number of weight must be an integer multiple of 2"),
                    return false);
    }

    return true;
}
bool GroupedMatmulSwigluQuantV2Tiling950::GetInputShapes(const gert::Shape*& xShape, const gert::Shape*& wShape,
                                                         const gert::Shape*& wScaleShape)
{
    auto xStorageShape = context_->GetInputShape(X_INDEX);
    OP_CHECK_IF(
        xStorageShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "x", "nullptr", "xStorageShape cannot be nullptr"),
        return false);
    xShape = &xStorageShape->GetOriginShape();
    auto wStorageShape = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    OP_CHECK_IF(wStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight", "nullptr",
                                                      "wStorageShape cannot be nullptr"),
                return false);
    wShape = &wStorageShape->GetOriginShape();
    auto scaleStorageShape = context_->GetDynamicInputShape(SCALE_INDEX, 0);
    OP_CHECK_IF(scaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "scale", "nullptr",
                                                      "scaleStorageShape cannot be nullptr"),
                return false);
    wScaleShape = &scaleStorageShape->GetOriginShape();
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::GetAndCheckXScaleShape(const gert::Shape*& xScaleShape)
{
    auto x1ScaleStorageShape = context_->GetInputShape(PER_TOKEN_SCALE_INDEX);
    OP_CHECK_IF(x1ScaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "x_scale", "nullptr",
                                                      "xScaleStorageShape cannot be nullptr"),
                return false);
    xScaleShape = &x1ScaleStorageShape->GetOriginShape();
    auto xScaleDimNum = xScaleShape->GetDimNum();
    OP_CHECK_IF(xScaleDimNum != MX_X_SCALE_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "x_scale", std::to_string(xScaleDimNum), "3"),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckMxPerGroupShape(const gert::Shape& xScaleShape,
                                                               const gert::Shape& wScaleShape, size_t weightCount,
                                                               bool isMultiWeightNz)
{
    if (isMultiWeightNz) {
        auto expectedKDimValue = GroupedMatmul::CeilDiv(inputParams_.kSize, MXFP_BASEK_FACTOR);
        uint64_t expectedWeightDim0 = inputParams_.transB ? inputParams_.nSize : inputParams_.kSize;
        uint64_t expectedWeightDim1 = inputParams_.transB ? inputParams_.kSize : inputParams_.nSize;
        uint64_t expectedScaleDim0 = inputParams_.transB ? inputParams_.nSize : expectedKDimValue;
        uint64_t expectedScaleDim1 = inputParams_.transB ? expectedKDimValue : inputParams_.nSize;
        const int64_t nzC0Size = IsFp4(inputParams_.bDtype) ? B4_NZ_C0_SIZE : B8_NZ_C0_SIZE;
        const int64_t outerC0Blocks = GroupedMatmul::CeilDiv(static_cast<int64_t>(expectedWeightDim1), nzC0Size);
        const int64_t outerN0Blocks = GroupedMatmul::CeilDiv(static_cast<int64_t>(expectedWeightDim0), NZ_INNER_SIZE);
        const gert::Shape expectedWeightStorage{outerC0Blocks, outerN0Blocks, NZ_INNER_SIZE, nzC0Size};
        for (size_t i = 0; i < weightCount; ++i) {
            auto curWStorageShape = context_->GetDynamicInputShape(WEIGHT_INDEX, i);
            auto curScaleStorageShape = context_->GetDynamicInputShape(SCALE_INDEX, i);
            OP_CHECK_IF(curWStorageShape == nullptr || curScaleStorageShape == nullptr,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight/weight_scale", "nullptr",
                                                              "dynamic weight and weightScale cannot be nullptr"),
                        return false);
            const auto* weightDesc = context_->GetDynamicInputDesc(WEIGHT_INDEX, i);
            const auto* scaleDesc = context_->GetDynamicInputDesc(SCALE_INDEX, i);
            OP_CHECK_IF(weightDesc == nullptr || weightDesc->GetDataType() != inputParams_.bDtype ||
                            ge::GetPrimaryFormat(weightDesc->GetStorageFormat()) != ge::FORMAT_FRACTAL_NZ,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            context_->GetNodeName(), ("weight[" + std::to_string(i) + "]").c_str(),
                            "each weight must use the same dtype as weight[0] and use NZ storage"),
                        return false);
            OP_CHECK_IF(
                scaleDesc == nullptr || scaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0 ||
                    !IsDenseFormat(static_cast<ge::Format>(ge::GetPrimaryFormat(scaleDesc->GetStorageFormat()))),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(),
                                                         ("weightScale[" + std::to_string(i) + "]").c_str(),
                                                         "each weightScale must use FLOAT8_E8M0 and dense storage"),
                return false);
            const gert::Shape& curWShape = curWStorageShape->GetOriginShape();
            const gert::Shape& curScaleShape = curScaleStorageShape->GetOriginShape();
            OP_CHECK_IF(curWStorageShape->GetStorageShape() != expectedWeightStorage,
                        OP_LOGE_FOR_INVALID_SHAPE(
                            context_->GetNodeName(), ("weight[" + std::to_string(i) + "] storage shape").c_str(),
                            ShapeToString(curWStorageShape->GetStorageShape()), ShapeToString(expectedWeightStorage)),
                        return false);
            OP_CHECK_IF(curScaleStorageShape->GetStorageShape() != curScaleShape,
                        OP_LOGE_FOR_INVALID_SHAPE(
                            context_->GetNodeName(), ("weightScale[" + std::to_string(i) + "] storage shape").c_str(),
                            ShapeToString(curScaleStorageShape->GetStorageShape()), ShapeToString(curScaleShape)),
                        return false);
            OP_CHECK_IF(curWShape.GetDimNum() != MIN_WEIGHT_ORIGIN_SHAPE_DIM ||
                            static_cast<uint64_t>(curWShape.GetDim(0)) != expectedWeightDim0 ||
                            static_cast<uint64_t>(curWShape.GetDim(BATCHED_MATRIX_ROW_DIM)) != expectedWeightDim1,
                        OP_LOGE_FOR_INVALID_SHAPE(inputParams_.opType, "weight", ShapeToString(curWShape),
                                                  ShapeDimsToString(expectedWeightDim0, expectedWeightDim1)),
                        return false);
            OP_CHECK_IF(
                curScaleShape.GetDimNum() != MX_MULTI_WEIGHT_SCALE_DIM ||
                    static_cast<uint64_t>(curScaleShape.GetDim(0)) != expectedScaleDim0 ||
                    static_cast<uint64_t>(curScaleShape.GetDim(BATCHED_MATRIX_ROW_DIM)) != expectedScaleDim1 ||
                    static_cast<uint64_t>(curScaleShape.GetDim(BATCHED_MATRIX_COLUMN_DIM)) != MXFP_MULTI_BASE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPE(
                    inputParams_.opType, "weight_scale", ShapeToString(curScaleShape),
                    ShapeDimsToString(expectedScaleDim0, expectedScaleDim1, MXFP_MULTI_BASE_SIZE)),
                return false);
        }
        OP_CHECK_IF(
            static_cast<uint64_t>(xScaleShape.GetDim(0)) != inputParams_.mSize ||
                static_cast<uint64_t>(xScaleShape.GetDim(SCALE_K_GROUP_DIM)) != expectedKDimValue ||
                static_cast<uint64_t>(xScaleShape.GetDim(SCALE_STORAGE_PAIR_DIM)) != MXFP_MULTI_BASE_SIZE,
            OP_LOGE_FOR_INVALID_SHAPE(inputParams_.opType, "x_scale", ShapeToString(xScaleShape),
                                      ShapeDimsToString(inputParams_.mSize, expectedKDimValue, MXFP_MULTI_BASE_SIZE)),
            return false);
    } else {
        OP_CHECK_IF(!CheckQuantParamsForMXTypeM(xScaleShape, wScaleShape),
                    OP_LOGE(inputParams_.opName, "CheckQuantParamsForMXTypeM failed."), return false);
    }
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeInputs()
{
    if (!activation_ && IsMXFp8Input()) {
        const auto* desc = context_->GetOptionalInputDesc(GroupedMatmulSwigluQuantV2Tiling::SMOOTH_SCALE_INDEX);
        const auto* shape = context_->GetOptionalInputShape(GroupedMatmulSwigluQuantV2Tiling::SMOOTH_SCALE_INDEX);
        // Graph mode may represent an omitted optional input with a rank-zero or zero-element placeholder.
        OP_CHECK_IF(
            (desc == nullptr) != (shape == nullptr) || (shape != nullptr && shape->GetStorageShape().GetDimNum() != 0 &&
                                                        shape->GetStorageShape().GetShapeSize() != 0),
            OP_LOGE(context_->GetNodeName(), "nonempty smooth_scale is not supported for MX A8W8"), return false);
    }
    OP_CHECK_IF(!CheckCoreNum(), OP_LOGE(inputParams_.opName, "CheckCoreNum failed."), return false);
    if (IsSplitSwigluMode()) {
        return AnalyzeV3Inputs();
    }
    const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    const bool is9201 = compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9201) ||
                        compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9202);
    if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        OP_CHECK_IF(is9201 && inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ,
                    OP_LOGE(inputParams_.opName, "On 9201/9202, pertoken quantization only supports ND weight."),
                    return false);
        return AnalyzeInputsPertoken();
    }
    const gert::Shape* xShape = nullptr;
    const gert::Shape* wShape = nullptr;
    const gert::Shape* wScaleShape = nullptr;
    if (!GetInputShapes(xShape, wShape, wScaleShape)) {
        return false;
    }
    auto scaleDimNum = wScaleShape->GetDimNum();
    size_t weightCount = GetDynamicInputCount(context_, WEIGHT_INDEX);
    size_t scaleCount = GetDynamicInputCount(context_, SCALE_INDEX);
    bool isMultiWeightNz = IsMxWeightNzMultiTensor(*wShape);
    OP_CHECK_IF(is9201 && !isMultiWeightNz && (weightCount != 1 || scaleCount != 1),
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    inputParams_.opName, "weight, weightScale",
                    ListToString(std::to_string(weightCount), std::to_string(scaleCount)),
                    "weight and weightScale must each contain one tensor for a packed expert axis"),
                return false);
    isMxWeightNzMultiTensor_ = isMultiWeightNz;
    size_t expectedScaleDim = isMultiWeightNz ? MX_MULTI_WEIGHT_SCALE_DIM : MX_WEIGHT_SCALE_DIM;
    OP_CHECK_IF(scaleDimNum != expectedScaleDim,
                OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "weight_scale", std::to_string(scaleDimNum),
                                             std::to_string(expectedScaleDim)),
                return false);
    const gert::Shape* xScaleShape = nullptr;
    if (!GetAndCheckXScaleShape(xScaleShape)) {
        return false;
    }
    OP_CHECK_IF(!SetGroupNum(GROUPLIST_INDEX), OP_LOGE(inputParams_.opName, "SetGroupNum failed."), return false);
    OP_CHECK_IF(isMultiWeightNz && weightCount != static_cast<size_t>(inputParams_.groupNum),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    inputParams_.opType, "weight", std::to_string(weightCount),
                    "weight tensor list size must equal group_list length " + std::to_string(inputParams_.groupNum)),
                return false);
    OP_CHECK_IF(isMultiWeightNz && scaleCount != weightCount,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    inputParams_.opType, "weight_scale", std::to_string(scaleCount),
                    "weightScale tensor list size must equal weight tensor list size " + std::to_string(weightCount)),
                return false);
    OP_CHECK_IF(!SetMKN(*xShape, *wShape), OP_LOGE(inputParams_.opName, "SetMKN failed."), return false);
    OP_CHECK_IF(!CheckDims(*xShape, *wShape), OP_LOGE(inputParams_.opName, "CheckDims failed."), return false);
    if (inputParams_.bQuantMode == optiling::QuantMode::MX_PERGROUP_MODE) {
        if (!CheckMxPerGroupShape(*xScaleShape, *wScaleShape, weightCount, isMultiWeightNz)) {
            return false;
        }
    }
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckCoreNum() const
{
    auto compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(inputParams_.opName, "compileInfo is nullptr."), return false);
    // Keep 950's existing Tensor API gate/fallback contract. Both native 9201
    // backends use MIX_AIC_1_1 and require the same core ratio as GMM.
    if (IsSplitSwigluMode() && compileInfo->npuArch_ != static_cast<int32_t>(NpuArch::DAV_9201)) {
        return true;
    }
    auto aicNum = compileInfo->aicNum_;
    auto aivNum = compileInfo->aivNum_;
    OP_CHECK_IF(aicNum == 0, OP_LOGE(inputParams_.opName, "aicNum should be positive integer, actual is %u.", aicNum),
                return false);
    const uint32_t coreRatio = (compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9201) ||
                                compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9202)) ?
                                   1U :
                                   GmmConstant::CORE_RATIO;
    OP_CHECK_IF(
        aivNum != coreRatio * aicNum,
        OP_LOGE(inputParams_.opName, "Expected %u AIVs per AIC, got AIC=%u, AIV=%u.", coreRatio, aicNum, aivNum),
        return false);
    return true;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::DoOpTiling()
{
    // These V3 variants require their TensorAPI implementation.
    if (IsV3A8W4() || activation_) {
        OP_CHECK_IF(
            !IsTensorApiCapable(),
            OP_LOGE(context_->GetNodeName(), "A8W4/A4W4 V3 requires the TensorAPI MX shape and platform constraints"),
            return ge::GRAPH_FAILED);
        useTensorApi_ = true;
    } else {
        const bool tensorApiListSupported = IsMxFp4WeightNz() || !isMxWeightNzMultiTensor_;
        useTensorApi_ = inputParams_.mSize != 0 && inputParams_.nSize != 0 && IsSplitSwigluMode() &&
                        tensorApiListSupported && IsTensorApiCapable();
    }
    if (useTensorApi_) {
        GroupedMatmulSwigluQuantTensorApiTiling::FillQuantParams(tensorApiTilingData_.gmmQuantParams, inputParams_);
        tensorApiTilingData_.swigluParams = swigluParams_;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(context_->GetRawTilingData()->GetCapacity() < tilingData_.GetDataSize(),
                OP_LOGE(context_->GetNodeName(),
                        "Tiling data buffer is too small, capacity %zu bytes is less than the required %zu bytes.",
                        context_->GetRawTilingData()->GetCapacity(), tilingData_.GetDataSize()),
                return ge::GRAPH_FAILED);
    SetGMMSwigluQuantSwigluParams(tilingData_.swigluParams, swigluParams_);
    tilingData_.gmmSwigluQuantParams.set_groupNum(inputParams_.groupNum);
    tilingData_.gmmSwigluQuantParams.set_groupListType(static_cast<uint8_t>(inputParams_.groupListType));
    tilingData_.gmmSwigluQuantParams.set_isMxWeightNzMultiTensor(static_cast<uint8_t>(isMxWeightNzMultiTensor_));
    auto attrs = context_->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dequantDtypeTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_DTYPE);
        int64_t dequantDtype = dequantDtypeTypePtr != nullptr ? static_cast<int64_t>(*dequantDtypeTypePtr) : 0L;
        if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
            tilingData_.gmmSwigluQuantParams.set_dequantDtype(static_cast<uint8_t>(dequantDtype));
        }
        const int64_t* quantDtypeTypePtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_DTYPE);
        int64_t quantDtype = quantDtypeTypePtr != nullptr ? static_cast<int64_t>(*quantDtypeTypePtr) : 0L;
        tilingData_.gmmSwigluQuantParams.set_quantDtype(static_cast<uint8_t>(quantDtype));
    }
    if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        return DoOpTilingPertoken();
    }
    if (IsSplitSwigluMode()) {
        tilingData_.gmmSwigluQuantParams.set_dequantDtype(0);
        tilingData_.gmmSwigluQuantParams.set_rowLen(0);
        tilingData_.gmmSwigluQuantParams.set_ubAvail(0);
    }
    OP_LOGD(inputParams_.opName, "%ld", LogQuantParams());
    return ge::GRAPH_SUCCESS;
}

int64_t GroupedMatmulSwigluQuantV2Tiling950::LogQuantParams()
{
    auto& params = tilingData_.gmmSwigluQuantParams;
    std::ostringstream oss;
    oss << "GMMQuantParams: groupNum = " << params.get_groupNum()
        << ", groupListType = " << static_cast<uint32_t>(params.get_groupListType())
        << ", quant_dtype = " << static_cast<int32_t>(params.get_quantDtype())
        << ", isMxWeightNzMultiTensor = " << static_cast<int32_t>(params.get_isMxWeightNzMultiTensor());
    OP_LOGD(inputParams_.opName, "%s", oss.str().c_str());
    return 0;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::DoLibApiTiling()
{
    if (IsV3A8W4()) {
        FillA8W4MatmulTiling();
        return ge::GRAPH_SUCCESS;
    }
    const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    if ((IsSplitSwigluMode() ||
         (compileInfo != nullptr && compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_3510))) &&
        inputParams_.bQuantMode == optiling::QuantMode::MX_PERGROUP_MODE &&
        (inputParams_.mSize == 0 || inputParams_.nSize == 0)) {
        // Both MX outputs are empty. Serialize their logical dimensions without tiling a zero-sized block.
        FillLegacyMatmulTiling();
        return ge::GRAPH_SUCCESS;
    }
    CalBasicBlock();
    if (useTensorApi_) {
        GroupedMatmulSwigluQuantTensorApiTiling::PrepareBasicBlockForL1(basicTiling_);
        if (npuArch_ == NpuArch::DAV_3510 && !activation_ && IsMxFp4WeightNz() &&
            inputParams_.kSize <= V3_FP4_SHORT_K_MAX && inputParams_.nSize >= V3_FP4_WIDE_N_MIN) {
            basicTiling_.baseM = std::min(basicTiling_.baseM, V3_FP4_WIDE_BASE_M);
            basicTiling_.baseN = V3_FP4_WIDE_BASE_N * GroupedMatmulSwigluQuantTensorApiTiling::SWIGLU_SPLIT;
            // Keep the FP4 B operand within one L0B half and reserve L0C for both N branches.
            basicTiling_.baseK = GroupedMatmulSwigluQuantTensorApiTiling::K_ALIGN;
            basicTiling_.dbL0c = 1;
        }
        if (npuArch_ == NpuArch::DAV_9201) {
            // baseN includes both SwiGLU halves; one AIV holds a single-side tile on DAV9201.
            const uint64_t singleSideBaseN =
                std::max(basicTiling_.baseN / GroupedMatmulSwigluQuantTensorApiTiling::SWIGLU_SPLIT, 1UL);
            const uint64_t ubBoundBaseM =
                GroupedMatmulSwigluQuantTensorApiTiling::DAV9201_UB_TILE_ELEMENTS / singleSideBaseN;
            const uint64_t alignedBaseM = ubBoundBaseM / GmmConstant::CUBE_BLOCK * GmmConstant::CUBE_BLOCK;
            basicTiling_.baseM = std::min(
                basicTiling_.baseM, std::min(GroupedMatmulSwigluQuantTensorApiTiling::DAV9201_UB_BASE_M, alignedBaseM));
        }
    } else {
        const auto cappedBaseM = std::min(basicTiling_.baseM, CGMCT_MAX_BASE_M);
        basicTiling_.baseM = GroupedMatmul::CeilAlign(cappedBaseM, GmmConstant::CUBE_BLOCK);
        if (compileInfo != nullptr && (compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9201) ||
                                       compileInfo->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9202))) {
            basicTiling_.baseN = GroupedMatmul::CeilAlign(
                std::min(basicTiling_.baseN, static_cast<uint64_t>(GmmConstant::BASIC_BLOCK_SIZE_128)),
                GmmConstant::CUBE_BLOCK);
        } else if (IsSplitSwigluMode()) {
            basicTiling_.baseN =
                GroupedMatmul::CeilAlign(std::min(basicTiling_.baseN, V3_MAX_BASE_N), GmmConstant::CUBE_BLOCK);
        }
    }
    ge::graphStatus l1TilingStatus = IsMxFp4WeightNz() ? CalWeightNzL1Tiling() : CalL1Tiling();
    OP_CHECK_IF(l1TilingStatus != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "CalL1Tiling failed"),
                return ge::GRAPH_FAILED);
    if (useTensorApi_) {
        GroupedMatmulSwigluQuantTensorApiTiling::RestoreBasicBlockAfterL1(basicTiling_);
        // Preserve V3's packed scale-factor decoding; changing it alters the L1 scale window.
        const uint32_t mxTypePara = static_cast<uint32_t>(
            (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_N_BIT) + (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_M_BIT) +
            (basicTiling_.scaleFactorB << SCALER_FACTOR_B_BIT) + basicTiling_.scaleFactorA);
        constexpr uint32_t SCALE_FACTOR_MASK = 0xFFU;
        GroupedMatmulSwigluQuantTensorApiTiling::FillMatmulTiling(
            tensorApiTilingData_.mmTilingData, inputParams_, basicTiling_, mxTypePara & SCALE_FACTOR_MASK,
            (mxTypePara >> SCALER_FACTOR_B_BIT) & SCALE_FACTOR_MASK);
        if (npuArch_ == NpuArch::DAV_9201) {
            // Concat-N keeps A, doubled-N B, and both scale windows in one L1 half.
            // Clamp scaleKAL1/scaleKBL1 in O(1) on the host instead of shrinking per-core on device.
            auto& mmTiling = tensorApiTilingData_.mmTilingData;
            const uint64_t halfL1Bytes = aicoreParams_.l1Size / DB_SIZE;
            const uint64_t aL1Bytes =
                GetSizeWithDataType(static_cast<uint64_t>(mmTiling.baseM) *
                                        GroupedMatmul::CeilAlign(static_cast<uint64_t>(mmTiling.kAL1), MX_GROUP_SIZE),
                                    inputParams_.aDtype);
            const uint64_t concatN =
                static_cast<uint64_t>(mmTiling.baseN) * GroupedMatmulSwigluQuantTensorApiTiling::SWIGLU_SPLIT;
            const uint64_t concatBL1Bytes = GetSizeWithDataType(
                concatN * GroupedMatmul::CeilAlign(static_cast<uint64_t>(mmTiling.kBL1), MX_GROUP_SIZE),
                inputParams_.bDtype);
            const uint64_t outerK =
                std::max(static_cast<uint64_t>(mmTiling.kAL1), static_cast<uint64_t>(mmTiling.kBL1));
            const uint64_t scaleGroupsPerOuterK = GroupedMatmul::CeilDiv(outerK, MX_GROUP_SIZE);
            constexpr uint64_t E8M0_PAIR_BYTES = 2UL;
            const uint64_t scaleBytesPerOuterK =
                scaleGroupsPerOuterK * (static_cast<uint64_t>(mmTiling.baseM) + concatN) * E8M0_PAIR_BYTES;
            if (halfL1Bytes > aL1Bytes + concatBL1Bytes && scaleBytesPerOuterK > 0UL) {
                const uint64_t maxOuterKCount =
                    std::max((halfL1Bytes - aL1Bytes - concatBL1Bytes) / scaleBytesPerOuterK, 1UL);
                const uint64_t maxScaleK = maxOuterKCount * outerK;
                if (static_cast<uint64_t>(mmTiling.scaleKAL1) > maxScaleK) {
                    mmTiling.scaleKAL1 = static_cast<uint32_t>(maxScaleK);
                    mmTiling.scaleKBL1 = static_cast<uint32_t>(maxScaleK);
                }
            }
            OP_LOGD(inputParams_.opName,
                    "TensorAPI matmul tiling: baseM=%lu, baseN=%lu, baseK=%lu, kAL1=%lu, kBL1=%lu, "
                    "scaleKAL1=%lu, scaleKBL1=%lu, dbL0C=%lu",
                    static_cast<uint64_t>(mmTiling.baseM), static_cast<uint64_t>(mmTiling.baseN),
                    static_cast<uint64_t>(mmTiling.baseK), static_cast<uint64_t>(mmTiling.kAL1),
                    static_cast<uint64_t>(mmTiling.kBL1), static_cast<uint64_t>(mmTiling.scaleKAL1),
                    static_cast<uint64_t>(mmTiling.scaleKBL1), static_cast<uint64_t>(mmTiling.dbL0C));
        }
        return ge::GRAPH_SUCCESS;
    }
    FillLegacyMatmulTiling();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::CalWeightNzL1Tiling()
{
    InitCommonL1TilingFields();
    if (inputParams_.kSize == 0) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t leftL1Size = 0;
    OP_CHECK_IF(CalcLeftL1Size(leftL1Size) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "CalcLeftL1Size failed"), return ge::GRAPH_FAILED);
    return CalWeightNzL1Depth(leftL1Size);
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::CalWeightNzL1Depth(uint64_t leftL1Size)
{
    uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
    uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);
    uint64_t baseScaleASize = 0;
    uint64_t baseScaleBSize = 0;
    CalcAlignedMxBaseScaleSize(baseScaleASize, baseScaleBSize);
    uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
    OP_CHECK_IF(leftL1Size < baseL1Size,
                OP_LOGE(context_->GetNodeName(), "L1 space overflow. Free L1Size : %lu Bytes, used space: %lu Bytes",
                        leftL1Size, baseL1Size),
                return ge::GRAPH_FAILED);

    uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1UL);
    basicTiling_.depthA1 = GetWeightNzDepthWithHighBW(std::min(inputParams_.mSize, basicTiling_.baseM));
    basicTiling_.depthB1 = GetWeightNzDepthWithHighBW(std::min(inputParams_.nSize, basicTiling_.baseN));
    if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
            std::max(basicTiling_.depthA1, basicTiling_.depthB1) * (baseScaleASize + baseScaleBSize) >
        leftL1Size) {
        basicTiling_.depthA1 = depthInit;
        basicTiling_.depthB1 = depthInit;
    }
    ModifyWeightNzDepthForUnalign(leftL1Size, baseASize, baseBSize, baseScaleASize + baseScaleBSize);
    CalStepKs();
    return CalWeightNzScaleFactors();
}

uint64_t GroupedMatmulSwigluQuantV2Tiling950::GetWeightNzDepthWithHighBW(uint64_t mnL1) const
{
    uint64_t baseKSize = GetSizeWithDataType(basicTiling_.baseK, inputParams_.aDtype);
    uint64_t depth = GroupedMatmul::CeilAlign(GroupedMatmul::CeilDiv(MTE2_MIN_LOAD_SIZE_V120, mnL1),
                                              static_cast<uint64_t>(GmmConstant::BASIC_BLOCK_SIZE_256)) /
                     baseKSize * DB_SIZE;
    uint64_t pow2Depth = POWER_OF_TWO;
    while (pow2Depth < depth) {
        pow2Depth *= POWER_OF_TWO;
    }
    return std::min(pow2Depth, GroupedMatmul::CeilDiv(inputParams_.kSize, basicTiling_.baseK) * DB_SIZE);
}

void GroupedMatmulSwigluQuantV2Tiling950::ModifyWeightNzDepthForUnalign(uint64_t leftL1Size, uint64_t baseASize,
                                                                        uint64_t baseBSize, uint64_t baseScaleABSize)
{
    if (inputParams_.kSize % GmmConstant::BASIC_BLOCK_SIZE_128 == 0) {
        return;
    }
    if (inputParams_.transA && (!inputParams_.transB || inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ)) {
        return;
    }
    if (!inputParams_.transA) {
        if (basicTiling_.depthA1 <= basicTiling_.depthB1) {
            uint64_t leftASize = leftL1Size - basicTiling_.depthB1 * baseBSize - basicTiling_.depthB1 * baseScaleABSize;
            while (basicTiling_.depthA1 * POWER_OF_TWO * baseASize <= leftASize) {
                basicTiling_.depthA1 *= POWER_OF_TWO;
            }
            if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
                    std::max(basicTiling_.depthA1, basicTiling_.depthB1) * baseScaleABSize >
                leftL1Size) {
                basicTiling_.depthA1 = basicTiling_.depthB1;
            }
        } else if (inputParams_.transB && inputParams_.bFormat == ge::FORMAT_ND) {
            uint64_t leftBSize = leftL1Size - basicTiling_.depthA1 * baseASize - basicTiling_.depthA1 * baseScaleABSize;
            while (basicTiling_.depthB1 * POWER_OF_TWO * baseBSize <= leftBSize) {
                basicTiling_.depthB1 *= POWER_OF_TWO;
            }
            if (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize +
                    std::max(basicTiling_.depthA1, basicTiling_.depthB1) * baseScaleABSize >
                leftL1Size) {
                basicTiling_.depthB1 = basicTiling_.depthA1;
            }
        }
    } else {
        while ((basicTiling_.depthA1 * baseASize -
                std::max(basicTiling_.depthA1, basicTiling_.depthB1 * POWER_OF_TWO) * baseScaleABSize) < leftL1Size) {
            basicTiling_.depthB1 *= POWER_OF_TWO;
        }
    }
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::CalBaseSizesAndScaleInit(uint64_t& baseScaleASize,
                                                                              uint64_t& baseScaleBSize,
                                                                              uint32_t& scaleInit)
{
    uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
    uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);
    baseScaleASize = GetSizeWithDataType(GroupedMatmul::CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseM,
                                         inputParams_.perTokenScaleDtype);
    baseScaleBSize = GetSizeWithDataType(GroupedMatmul::CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseN,
                                         inputParams_.scaleDtype);
    OP_CHECK_IF(baseScaleASize == 0 || baseScaleBSize == 0,
                OP_LOGE(context_->GetNodeName(),
                        "When m(%lu)/n(%lu)/k(%lu)/groupNum(%lu) in mx quant mode, baseScaleASize(%lu bytes) and "
                        "baseScaleBSize(%lu bytes) should not be equal to 0.",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum,
                        baseScaleASize, baseScaleBSize),
                return ge::GRAPH_FAILED);
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t baseBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t leftL1Size =
        aicoreParams_.l1Size - (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize + baseBiasSize);
    scaleInit = static_cast<uint32_t>(
        leftL1Size / (std::max(basicTiling_.depthA1, basicTiling_.depthB1) * (baseScaleASize + baseScaleBSize)));
    OP_CHECK_IF(
        scaleInit == 0,
        OP_LOGE(context_->GetNodeName(),
                "When m(%lu)/n(%lu)/k(%lu)/groupNum(%lu) in mx quant mode, scaleFactor should not be equal to 0.",
                inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::CalScaleFactors(uint64_t baseScaleASize, uint64_t baseScaleBSize,
                                                                     uint32_t scaleInit)
{
    uint32_t scaleFactorAMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V120 / baseScaleASize), SCALER_FACTOR_MAX);
    uint32_t scaleFactorBMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V120 / baseScaleBSize), SCALER_FACTOR_MAX);
    OP_CHECK_IF(scaleFactorAMax == 0 || scaleFactorBMax == 0,
                OP_LOGE(context_->GetNodeName(),
                        "When m(%lu)/n(%lu)/k(%lu)/groupNum(%lu) in mx quant mode, scaleFactorAMax(%u) and "
                        "scaleFactorBMax(%u) should not be equal to 0.",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum,
                        scaleFactorAMax, scaleFactorBMax),
                return ge::GRAPH_FAILED);
    uint32_t scaleFactorA =
        static_cast<uint32_t>(GroupedMatmul::CeilDiv(inputParams_.kSize, basicTiling_.stepKa * basicTiling_.baseK));
    uint32_t scaleFactorB =
        static_cast<uint32_t>(GroupedMatmul::CeilDiv(inputParams_.kSize, basicTiling_.stepKb * basicTiling_.baseK));
    basicTiling_.scaleFactorA = std::max(SCALER_FACTOR_MIN, scaleFactorA);
    basicTiling_.scaleFactorB = std::max(SCALER_FACTOR_MIN, scaleFactorB);
    basicTiling_.scaleFactorA = std::min(scaleFactorAMax, basicTiling_.scaleFactorA);
    basicTiling_.scaleFactorB = std::min(scaleFactorBMax, basicTiling_.scaleFactorB);

    if (basicTiling_.scaleFactorA > scaleInit && basicTiling_.scaleFactorB > scaleInit) {
        if (basicTiling_.depthA1 >= basicTiling_.depthB1) {
            basicTiling_.scaleFactorA = scaleInit;
            basicTiling_.scaleFactorB = scaleInit * basicTiling_.depthA1 / basicTiling_.depthB1;
        } else {
            basicTiling_.scaleFactorA = scaleInit * basicTiling_.depthB1 / basicTiling_.depthA1;
            basicTiling_.scaleFactorB = scaleInit;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::CalWeightNzScaleFactors()
{
    uint64_t baseScaleASize = 0;
    uint64_t baseScaleBSize = 0;
    uint32_t scaleInit = 0;
    if (CalBaseSizesAndScaleInit(baseScaleASize, baseScaleBSize, scaleInit) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CalScaleFactors(baseScaleASize, baseScaleBSize, scaleInit) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(basicTiling_.scaleFactorA < SCALER_FACTOR_MIN || basicTiling_.scaleFactorA > SCALER_FACTOR_MAX ||
                    basicTiling_.scaleFactorB < SCALER_FACTOR_MIN || basicTiling_.scaleFactorB > SCALER_FACTOR_MAX,
                OP_LOGE(context_->GetNodeName(),
                        "When m(%lu)/n(%lu)/k(%lu)/groupNum(%lu) in mx quant mode, scaleFactorA(%u) and "
                        "scaleFactorB(%u) should be in range [%u, %u].",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum,
                        basicTiling_.scaleFactorA, basicTiling_.scaleFactorB, SCALER_FACTOR_MIN, SCALER_FACTOR_MAX),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::PostTiling()
{
    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(
        rawTilingData == nullptr || rawTilingData->GetData() == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "tilingData", "does not support nullptr"),
        return ge::GRAPH_FAILED);
    context_->SetBlockDim(aicoreParams_.aicNum);
    context_->SetScheduleMode(1);
    if (useTensorApi_) {
        // SaveTilingDataToContext checks 8-byte alignment and memcpy_s capacity before setting the data size.
        return SaveTilingDataToContext(tensorApiTilingData_);
    }
    OP_CHECK_IF(tilingData_.GetDataSize() % sizeof(uint64_t) != 0,
                OP_LOGE(context_->GetNodeName(), "Tiling data size[%zu bytes] is not aligned to 8 bytes.",
                        tilingData_.GetDataSize()),
                return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedMatmulSwigluQuantV2Tiling950::GetTilingKey() const
{
    if (IsV3A8W4()) {
        return GMMSQ_V3_A8W4_KEY_ID;
    }
    const uint64_t kernelType =
        useTensorApi_ ? GMM_SWIGLU_QUANT_TENSOR_LEVEL_KERNEL_TYPE : GMM_SWIGLU_QUANT_ORIGINAL_KERNEL_TYPE;
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transB), static_cast<uint64_t>(inputParams_.transA),
                              kernelType);
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsB8(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2 || dtype == ge::DT_INT8 ||
           dtype == ge::DT_HIFLOAT8;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckDtypePertoken()
{
    OP_CHECK_IF(!(IsB8(inputParams_.aDtype) && IsB8(inputParams_.bDtype)),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    inputParams_.opType, "x, weight",
                    ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                 ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                    "the dtypes of x and weight must be within the range FLOAT8, INT8 or HIFLOAT8"),
                return false);
    if (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        const bool isInt8 = inputParams_.aDtype == ge::DT_INT8;
        OP_CHECK_IF(isInt8 && (inputParams_.bDtype != ge::DT_INT8 || inputParams_.outDataDtype != ge::DT_INT8),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opType, "x, weight, y",
                        ListToString(ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                                     ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype)),
                        "in per-token mode, when weight format is FRACTAL_NZ and x dtype is INT8, "
                        "weight and y dtypes must be INT8"),
                    return false);
        const bool isHifloat8 = inputParams_.aDtype == ge::DT_HIFLOAT8;
        OP_CHECK_IF(
            isHifloat8 && (inputParams_.bDtype != ge::DT_HIFLOAT8 || inputParams_.outDataDtype != ge::DT_HIFLOAT8),
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                inputParams_.opType, "x, weight, y",
                ListToString(ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                             ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype)),
                "in per-token mode, when weight format is FRACTAL_NZ and x dtype is HIFLOAT8, "
                "weight and y dtypes must be HIFLOAT8"),
            return false);
        const bool isFp8 = inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2;
        OP_CHECK_IF(isFp8 && (inputParams_.bDtype != ge::DT_FLOAT8_E4M3FN ||
                              (inputParams_.outDataDtype != ge::DT_FLOAT8_E4M3FN &&
                               inputParams_.outDataDtype != ge::DT_FLOAT8_E5M2)),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        inputParams_.opType, "x, weight, y",
                        ListToString(ListToString(ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype),
                                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype)),
                                     ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype)),
                        "in per-token mode, when weight format is FRACTAL_NZ and x dtype is FLOAT8, "
                        "weight dtype must be FLOAT8_E4M3FN and y dtype must be FLOAT8_E4M3FN or FLOAT8_E5M2"),
                    return false);
    }
    OP_CHECK_IF(
        inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "x_scale",
                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype), "DT_FLOAT"),
        return false);
    OP_CHECK_IF(!(inputParams_.scaleDtype == ge::DT_FLOAT || inputParams_.scaleDtype == ge::DT_BF16 ||
                  (inputParams_.scaleDtype == ge::DT_FLOAT16 && inputParams_.aDtype == ge::DT_INT8)),
                OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "weight_scale",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype),
                                          "DT_FLOAT, DT_BF16 or DT_FLOAT16 when x dtype is DT_INT8"),
                return false);
    OP_CHECK_IF(!IsB8(inputParams_.outDataDtype),
                OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "y",
                                          ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype),
                                          "FLOAT8, INT8 or HIFLOAT8"),
                return false);
    OP_CHECK_IF(
        inputParams_.outScaleDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(inputParams_.opType, "out_scale",
                                  ge::TypeUtils::DataTypeToSerialString(inputParams_.outScaleDtype), "DT_FLOAT"),
        return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckPertokenWeightNzShape(const gert::Shape& wShape,
                                                                     const gert::Shape& wStorageShape) const
{
    OP_CHECK_IF(
        wShape.GetDimNum() != PERTOKEN_WEIGHT_ORIGIN_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "weight origin shape", std::to_string(wShape.GetDimNum()),
                                     std::to_string(PERTOKEN_WEIGHT_ORIGIN_DIM)),
        return false);
    OP_CHECK_IF(wStorageShape.GetDimNum() != PERTOKEN_WEIGHT_NZ_STORAGE_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "weight storage shape",
                                             std::to_string(wStorageShape.GetDimNum()),
                                             std::to_string(PERTOKEN_WEIGHT_NZ_STORAGE_DIM)),
                return false);

    const int64_t groupNum = wShape.GetDim(0);
    const int64_t n1 = inputParams_.transB ? GroupedMatmul::CeilDiv(inputParams_.kSize, B8_NZ_C0_SIZE) :
                                             GroupedMatmul::CeilDiv(inputParams_.nSize, B8_NZ_C0_SIZE);
    const int64_t k1 = inputParams_.transB ? GroupedMatmul::CeilDiv(inputParams_.nSize, NZ_INNER_SIZE) :
                                             GroupedMatmul::CeilDiv(inputParams_.kSize, NZ_INNER_SIZE);
    const gert::Shape expectedStorageShape{groupNum, n1, k1, NZ_INNER_SIZE, B8_NZ_C0_SIZE};
    OP_CHECK_IF(wStorageShape != expectedStorageShape,
                OP_LOGE_FOR_INVALID_SHAPE(inputParams_.opType, "weight storage shape", ShapeToString(wStorageShape),
                                          ShapeToString(expectedStorageShape)),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeInputsPertoken()
{
    // Valid group prefixes and the sum of group lengths are bounded by M (TCubeTiling::M).
    OP_CHECK_IF(inputParams_.mSize > INT32_MAX,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "M", std::to_string(inputParams_.mSize),
                                                      "per-token M must fit in int32"),
                return false);
    auto wStorageShape = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    OP_CHECK_IF(wStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight", "nullptr",
                                                      "wStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& wShape = wStorageShape->GetOriginShape();
    const gert::Shape& wNzStorageShape = wStorageShape->GetStorageShape();
    auto scaleStorageShape = context_->GetDynamicInputShape(SCALE_INDEX, 0);
    OP_CHECK_IF(scaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "weight_scale", "nullptr",
                                                      "scaleStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& wScaleShape = scaleStorageShape->GetStorageShape();
    auto scaleDimNum = wScaleShape.GetDimNum();
    OP_CHECK_IF(scaleDimNum != PRECHANNEL_WEIGHT_SCALE_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "weight_scale", std::to_string(scaleDimNum), "2"),
                return false);
    auto x1ScaleStorageShape = context_->GetInputShape(PER_TOKEN_SCALE_INDEX);
    OP_CHECK_IF(x1ScaleStorageShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "x_scale", "nullptr",
                                                      "xScaleStorageShape cannot be nullptr"),
                return false);
    const gert::Shape& xScaleShape = x1ScaleStorageShape->GetOriginShape();
    auto xScaleDimNum = xScaleShape.GetDimNum();
    OP_CHECK_IF(xScaleDimNum != PERTOKEN_X_SCALE_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIM(inputParams_.opType, "x_scale", std::to_string(xScaleDimNum), "1"),
                return false);
    OP_CHECK_IF(!SetGroupNum(GROUPLIST_INDEX), OP_LOGE(inputParams_.opName, "SetGroupNum failed."), return false);
    OP_CHECK_IF(wShape.GetDimNum() != PERTOKEN_WEIGHT_ORIGIN_DIM ||
                    static_cast<uint64_t>(wShape.GetDim(0)) != inputParams_.groupNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    inputParams_.opType, "weight", ShapeToString(wShape),
                    ("weight rank must be " + std::to_string(PERTOKEN_WEIGHT_ORIGIN_DIM) +
                     " and its first dimension must equal groupList length " + std::to_string(inputParams_.groupNum))
                        .c_str()),
                return false);
    OP_CHECK_IF(static_cast<uint64_t>(wScaleShape.GetDim(0)) != inputParams_.groupNum ||
                    static_cast<uint64_t>(wScaleShape.GetDim(BATCHED_MATRIX_ROW_DIM)) != inputParams_.nSize,
                OP_LOGE_FOR_INVALID_SHAPE(inputParams_.opType, "weight_scale", ShapeToString(wScaleShape),
                                          ShapeDimsToString(inputParams_.groupNum, inputParams_.nSize)),
                return false);
    OP_CHECK_IF(static_cast<uint64_t>(xScaleShape.GetDim(0)) != inputParams_.mSize,
                OP_LOGE_FOR_INVALID_SHAPE(inputParams_.opType, "x_scale", ShapeToString(xScaleShape),
                                          ShapeDimsToString(inputParams_.mSize)),
                return false);
    if (inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_CHECK_IF(inputParams_.nSize == 0 || inputParams_.nSize % GmmConstant::WEIGHTNZ_64 != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        inputParams_.opType, "weight", ShapeToString(wShape),
                        "in per-token B8 mode, N of FRACTAL_NZ weight must be positive and aligned to 64"),
                    return false);
        if (!CheckPertokenWeightNzShape(wShape, wNzStorageShape)) {
            return false;
        }
    }
    OP_CHECK_IF(inputParams_.nSize % GmmConstant::EVEN_FACTOR != 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(inputParams_.opType, "weight", ShapeToString(wShape),
                                                      "n axis element number of weight must be an even number"),
                return false);
    return true;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::DoOpTilingPertoken()
{
    const uint64_t rowLen = inputParams_.nSize >> 1;
    OP_CHECK_IF(rowLen == 0 || rowLen > UINT32_MAX,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opType, "per-token output row length",
                                                      std::to_string(rowLen),
                                                      "Expected [1, " + std::to_string(UINT32_MAX) + "]"),
                return ge::GRAPH_FAILED);
    const uint64_t alignedRowLen = (rowLen + GmmConstant::SCALER_FACTOR_M_BIT - 1) / GmmConstant::SCALER_FACTOR_M_BIT *
                                   GmmConstant::SCALER_FACTOR_M_BIT;
    const uint64_t calcDbSize = alignedRowLen * GmmConstant::DB_REQUIRED_BYTES_SIZE;
    OP_CHECK_IF(aicoreParams_.ubSize < calcDbSize + GmmConstant::RESERVED_LENGTH,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    inputParams_.opType, "N", std::to_string(inputParams_.nSize),
                    "per-token quantization requires " + std::to_string(calcDbSize) + " bytes per row plus " +
                        std::to_string(GmmConstant::RESERVED_LENGTH) + " reserved bytes, but UB size is " +
                        std::to_string(aicoreParams_.ubSize) + " bytes"),
                return ge::GRAPH_FAILED);
    uint64_t maxUseUbSize = aicoreParams_.ubSize - GmmConstant::RESERVED_LENGTH;
    uint32_t ubAvail = static_cast<uint32_t>(maxUseUbSize / calcDbSize);
    tilingData_.gmmSwigluQuantParams.set_rowLen(static_cast<uint32_t>(rowLen));
    tilingData_.gmmSwigluQuantParams.set_ubAvail(ubAvail);
    OP_LOGD(inputParams_.opName, "%ld", LogPertokenQuantParams());
    return ge::GRAPH_SUCCESS;
}

int64_t GroupedMatmulSwigluQuantV2Tiling950::LogPertokenQuantParams()
{
    auto& params = tilingData_.gmmSwigluQuantParams;
    std::ostringstream oss;
    oss << "GMMQuantParams: groupNum = " << params.get_groupNum()
        << ", groupListType = " << static_cast<uint32_t>(params.get_groupListType())
        << ", quantDtype = " << static_cast<int32_t>(params.get_quantDtype())
        << ", dequantDtype = " << static_cast<uint32_t>(params.get_dequantDtype())
        << ", rowLen = " << params.get_rowLen() << ", ubAvail = " << params.get_ubAvail();
    OP_LOGD(inputParams_.opName, "%s", oss.str().c_str());
    return 0;
}

ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = GmmConstant::SYS_WORKSPACE_SIZES;
    if (inputParams_.aQuantMode == optiling::QuantMode::PERTOKEN_MODE) {
        optiling::GMMSwigluQuantParams& params = tilingData_.gmmSwigluQuantParams;
        uint32_t workSize = 1;
        if (params.get_dequantDtype() == 1 || params.get_dequantDtype() == GmmConstant::BF16_VALUE) {
            workSize = GmmConstant::BF16_WORKSIZE;
        } else {
            workSize = GmmConstant::FP32_WORKSIZE;
        }
        workspaces[0] += static_cast<size_t>(inputParams_.nSize >> 1) * inputParams_.mSize * workSize;
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus GroupedMatmulSwigluQuantV2Tiling950::GetPlatformInfo()
{
    // The base-class fallback reads GMMCompileInfo, whose layout differs from this operator's compile info.
    if (context_->GetPlatformInfo() != nullptr) {
        auto status = GroupedQmmTiling::GetPlatformInfo();
        if (status != ge::GRAPH_SUCCESS) {
            return status;
        }
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        aivNum_ = platform.GetCoreNumAiv();
        return ge::GRAPH_SUCCESS;
    }

    const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context_->GetNodeName(), "compileInfo is nullptr"),
                return ge::GRAPH_FAILED);
    aicoreParams_.aicNum = compileInfo->aicNum_;
    aicoreParams_.ubSize = compileInfo->ubSize_;
    aicoreParams_.l1Size = compileInfo->l1Size_;
    aicoreParams_.l0cSize = compileInfo->l0CSize_;
    aivNum_ = compileInfo->aivNum_;
    npuArch_ = static_cast<NpuArch>(compileInfo->npuArch_);
    return ge::GRAPH_SUCCESS;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeActivationAttrs()
{
    const auto* attrs = context_->GetAttrs();
    int64_t dequantMode = 0, dequantDtype = 0, groupListType = 0, swigluMode = 0;
    bool transposeWeight = false;
    namespace Activation = GroupedMatmulActivationParams;
    const char* actType = attrs == nullptr ? nullptr : attrs->GetAttrPointer<char>(Activation::ATTR_INDEX_ACT_TYPE);
    if (!ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_DEQUANT_MODE, dequantMode) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_DEQUANT_DTYPE, dequantDtype) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_GROUP_LIST_TYPE, groupListType) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_SWIGLU_MODE, swigluMode) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_CLAMP_LIMIT, swigluParams_.clampLimit) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_GLU_ALPHA, swigluParams_.gluAlpha) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_GLU_BIAS, swigluParams_.gluBias) ||
        !ReadV3Attr(context_, attrs, Activation::ATTR_INDEX_TRANSPOSE_WEIGHT, transposeWeight)) {
        return false;
    }
    // Mode 0 is retained for the legacy activation kernel contract.
    // The public activation ACLNN/Torch interfaces only accept mode 2.
    OP_CHECK_IF(dequantMode != static_cast<int64_t>(MXQuantMode) || dequantDtype != 0 || actType == nullptr ||
                    std::string(actType) != "swiglu" || (swigluMode != 0 && swigluMode != V3_SWIGLU_MODE) ||
                    (groupListType != 0 && groupListType != 1),
                OP_LOGE(context_->GetNodeName(),
                        "unsupported activation attributes: dequant_mode=%ld, dequant_dtype=%ld, act_type=%s, "
                        "swiglu_mode=%ld, group_list_type=%ld. Expected dequant_mode=%ld (MX), dequant_dtype=0, "
                        "act_type=swiglu, swiglu_mode=0 or %ld, group_list_type=0 (cumulative) or 1 (count).",
                        dequantMode, dequantDtype, actType == nullptr ? "nullptr" : actType, swigluMode, groupListType,
                        static_cast<long>(MXQuantMode), static_cast<long>(V3_SWIGLU_MODE)),
                return false);
    OP_CHECK_IF(swigluMode == V3_SWIGLU_MODE &&
                    (!std::isfinite(swigluParams_.clampLimit) || swigluParams_.clampLimit <= 0 ||
                     !std::isfinite(swigluParams_.gluAlpha) || !std::isfinite(swigluParams_.gluBias)),
                OP_LOGE(context_->GetNodeName(),
                        "invalid SwiGLU floating attributes: clamp_limit=%f, glu_alpha=%f, glu_bias=%f, all must be "
                        "finite and clamp_limit must be positive",
                        swigluParams_.clampLimit, swigluParams_.gluAlpha, swigluParams_.gluBias),
                return false);
    const auto* tuning = attrs->GetListInt(Activation::ATTR_INDEX_TUNING_CONFIG);
    OP_CHECK_IF(tuning != nullptr && tuning->GetSize() != 0,
                OP_LOGE(context_->GetNodeName(), "tuning_config must be empty, but got size %zu.", tuning->GetSize()),
                return false);
    const size_t biasCount = GetDynamicInputCount(context_, Activation::BIAS_INDEX);
    if (biasCount != 0) {
        const auto* biasShape = context_->GetDynamicInputShape(Activation::BIAS_INDEX, 0);
        OP_CHECK_IF(
            biasCount != 1 || biasShape == nullptr || biasShape->GetOriginShape().GetDimNum() != 1 ||
                biasShape->GetOriginShape().GetDim(0) != 0,
            OP_LOGE(context_->GetNodeName(),
                    "bias TensorList must be absent or contain one empty 1D tensor. "
                    "Count=%zu, first shape=%s.",
                    biasCount,
                    biasShape == nullptr ? "missing" : Ops::Base::ToString(biasShape->GetOriginShape()).c_str()),
            return false);
    }
    swigluParams_.swigluMode = swigluMode;
    inputParams_.transA = false;
    inputParams_.transB = transposeWeight;
    inputParams_.groupListType = static_cast<int8_t>(groupListType);
    inputParams_.groupType = SPLIT_M;
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeV3Attrs()
{
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "attrs is nullptr"), return false);

    int64_t quantDtype = 0;
    bool transposeWeight = false;
    int64_t groupListType = 0;
    int64_t swigluMode = V3_SWIGLU_MODE;
    int64_t scaleAlg = V3_SCALE_ALG_OCP;
    float dstTypeMax = V3_DEFAULT_DST_TYPE_MAX;
    const char* roundMode = attrs->GetAttrPointer<char>(GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_ROUND_MODE);
    if (!ReadV3Attr(context_, attrs, ATTR_INDEX_QUANT_DTYPE, quantDtype) ||
        !ReadV3Attr(context_, attrs, ATTR_INDEX_TRANS_W, transposeWeight) ||
        !ReadV3Attr(context_, attrs, ATTR_INDEX_GROUP_LIST_TYPE, groupListType) ||
        !ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_SWIGLU_MODE, swigluMode) ||
        !ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_CLAMP_LIMIT,
                    swigluParams_.clampLimit) ||
        !ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_GLU_ALPHA, swigluParams_.gluAlpha) ||
        !ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_GLU_BIAS, swigluParams_.gluBias)) {
        return false;
    }
    OP_CHECK_IF(roundMode == nullptr, OP_LOGE(context_->GetNodeName(), "Required round_mode is null."), return false);
    if (!ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_SCALE_ALG, scaleAlg) ||
        !ReadV3Attr(context_, attrs, GroupedMatmulSwigluQuantV2Tiling::ATTR_INDEX_DST_TYPE_MAX, dstTypeMax)) {
        return false;
    }

    if (!CheckV3Attrs(quantDtype, transposeWeight, groupListType, swigluMode, roundMode, scaleAlg, dstTypeMax)) {
        return false;
    }
    swigluParams_.swigluMode = swigluMode;
    // roundMode is validated above and the only supported value is rint.
    // Encode it explicitly so the V3 tiling payload carries the effective
    // quantization attributes even though the current kernel has one mode.
    swigluParams_.roundMode = 0;
    swigluParams_.scaleAlg = static_cast<uint8_t>(scaleAlg);
    swigluParams_.dstTypeMax = dstTypeMax;
    inputParams_.transA = false;
    inputParams_.transB = transposeWeight;
    inputParams_.groupListType = static_cast<int8_t>(groupListType);
    // Quantization modes and dequant dtype follow the same contract as the V2 MX path.
    return ValidateAttrsCommon();
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeV3Dtype()
{
    if (!LoadDescsAndDtypes()) {
        return false;
    }
    auto xDesc = context_->GetInputDesc(X_INDEX);
    auto xScaleDesc = context_->GetInputDesc(PER_TOKEN_SCALE_INDEX);
    auto groupListDesc = context_->GetInputDesc(GROUPLIST_INDEX);
    auto weightDesc = context_->GetDynamicInputDesc(WEIGHT_INDEX, 0);
    auto weightScaleDesc = context_->GetDynamicInputDesc(SCALE_INDEX, 0);
    auto yDesc = context_->GetOutputDesc(Y_DATA_INDEX);
    auto yScaleDesc = context_->GetOutputDesc(Y_SCALE_INDEX);
    OP_CHECK_IF(xDesc == nullptr || xScaleDesc == nullptr || groupListDesc == nullptr || weightDesc == nullptr ||
                    weightScaleDesc == nullptr || yDesc == nullptr || (!activation_ && yScaleDesc == nullptr),
                OP_LOGE(context_->GetNodeName(),
                        "Missing descriptor (1 means missing): x=%d, x_scale=%d, group_list=%d, weight=%d, "
                        "weight_scale=%d, y=%d, required y_scale=%d.",
                        xDesc == nullptr, xScaleDesc == nullptr, groupListDesc == nullptr, weightDesc == nullptr,
                        weightScaleDesc == nullptr, yDesc == nullptr, !activation_ && yScaleDesc == nullptr),
                return false);

    inputParams_.cDtype = ge::DT_FLOAT;
    inputParams_.biasDtype = ge::DT_FLOAT;
    inputParams_.hasBias = false;
    inputParams_.isSingleX = true;
    const auto* firstWeight = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    inputParams_.isSingleW = firstWeight == nullptr || firstWeight->GetOriginShape().GetDimNum() != 2;
    inputParams_.isSingleY = true;
    inputParams_.aFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetFormat().GetStorageFormat()));
    inputParams_.bFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(weightDesc->GetFormat().GetStorageFormat()));
    inputParams_.scaleFormat =
        static_cast<ge::Format>(ge::GetPrimaryFormat(weightScaleDesc->GetFormat().GetStorageFormat()));
    inputParams_.cFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(yDesc->GetFormat().GetStorageFormat()));
    inputParams_.aQuantMode = QuantMode::MX_PERGROUP_MODE;
    inputParams_.bQuantMode = QuantMode::MX_PERGROUP_MODE;

    return CheckV3DtypeAndFormat();
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3ShapeAndScale(const gert::Shape& xShape,
                                                               const gert::Shape& weightShape,
                                                               const gert::Shape& weightStorageShape,
                                                               const gert::Shape& weightScaleShape,
                                                               const gert::Shape& groupListShape) const
{
    OP_CHECK_IF(xShape.GetDimNum() != V3_X_DIM_NUM,
                OP_LOGE(context_->GetNodeName(), "x rank must be 2, but is %zu.", xShape.GetDimNum()), return false);
    OP_CHECK_IF(groupListShape.GetDimNum() != V3_GROUP_LIST_DIM_NUM,
                OP_LOGE(context_->GetNodeName(), "group_list rank must be 1, but got %zu.", groupListShape.GetDimNum()),
                return false);
    OP_CHECK_IF(weightShape.GetDimNum() != V3_WEIGHT_VIEW_DIM_NUM,
                OP_LOGE(context_->GetNodeName(), "weight view rank must be 3, but got %zu.", weightShape.GetDimNum()),
                return false);

    const int64_t m = xShape.GetDim(0);
    const int64_t k = xShape.GetDim(X_K_DIM);
    const int64_t e = groupListShape.GetDim(0);
    const int64_t n = inputParams_.transB ? weightShape.GetDim(BATCHED_MATRIX_ROW_DIM) :
                                            weightShape.GetDim(BATCHED_MATRIX_COLUMN_DIM);
    const int64_t weightK = inputParams_.transB ? weightShape.GetDim(BATCHED_MATRIX_COLUMN_DIM) :
                                                  weightShape.GetDim(BATCHED_MATRIX_ROW_DIM);
    const int64_t kScale = GroupedMatmul::CeilDiv(k, V3_MX_GROUP_SIZE);
    const bool emptyOutput = m == 0 || n == 0;
    OP_CHECK_IF(
        m < 0 || k < 0 || (k == 0 && !emptyOutput),
        OP_LOGE(context_->GetNodeName(),
                "M must be non-negative; K must be positive unless M or N is zero. M=%ld, K=%ld, N=%ld.", m, k, n),
        return false);
    OP_CHECK_IF(e <= 0 || e > V3_MAX_GROUP_NUM,
                OP_LOGE(context_->GetNodeName(), "group_list length must be in [1, 1024], but got %ld", e),
                return false);
    OP_CHECK_IF(weightShape.GetDim(0) != e || weightK != k || n < 0,
                OP_LOGE(context_->GetNodeName(),
                        "weight view must be (E=%ld, K=%ld, N>=0) or transposed (E=%ld, N>=0, K=%ld), "
                        "but got %s (transposeWeight=%d, weightK=%ld, N=%ld).",
                        e, k, e, k, ShapeToString(weightShape).c_str(), inputParams_.transB, weightK, n),
                return false);
    const bool isMxfp4A4W4 = IsFp4(inputParams_.aDtype);
    const int64_t nAlignment = (isMxfp4A4W4 || IsV3A8W4()) ? V3_MXFP8_N_ALIGN * V3_SWIGLU_SPLIT : V3_MXFP8_N_ALIGN;
    OP_CHECK_IF(n % nAlignment != 0, OP_LOGE(context_->GetNodeName(), "N=%ld must be divisible by %ld.", n, nAlignment),
                return false);
    OP_CHECK_IF(
        (IsV3A8W4() || (activation_ && isMxfp4A4W4)) && k % GroupedMatmulSwigluQuantTensorApiTiling::K_ALIGN != 0,
        OP_LOGE(context_->GetNodeName(), "V3 requires K=%ld to be divisible by %lu.", k,
                GroupedMatmulSwigluQuantTensorApiTiling::K_ALIGN),
        return false);
    OP_CHECK_IF(isMxfp4A4W4 && !(emptyOutput && k == 0) && (k <= 2 || k % 2 != 0),
                OP_LOGE(context_->GetNodeName(), "MXFP4 requires even K greater than 2, but K=%ld.", k), return false);
    return CheckV3WeightStorageShape(weightStorageShape, e, k, n) &&
           CheckV3WeightScaleShape(weightScaleShape, e, kScale, n);
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3OutputShape() const
{
    auto xStorage = context_->GetInputShape(X_INDEX);
    auto weightStorage = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    auto outputStorage = context_->GetOutputShape(Y_DATA_INDEX);
    if (activation_) {
        OP_CHECK_IF(xStorage == nullptr || weightStorage == nullptr || outputStorage == nullptr,
                    OP_LOGE(context_->GetNodeName(), "Missing shape (1 means missing): x=%d, weight=%d, y=%d.",
                            xStorage == nullptr, weightStorage == nullptr, outputStorage == nullptr),
                    return false);
        const auto& xs = xStorage->GetOriginShape();
        const auto& ws = weightStorage->GetOriginShape();
        const auto& ys = outputStorage->GetOriginShape();
        const int64_t n = ws.GetDim(inputParams_.transB ? BATCHED_MATRIX_ROW_DIM : BATCHED_MATRIX_COLUMN_DIM);
        OP_CHECK_IF(ys.GetDimNum() != V3_OUTPUT_DIM_NUM || ys.GetDim(0) != xs.GetDim(0) ||
                        ys.GetDim(OUTPUT_N_DIM) != n / V3_SWIGLU_SPLIT,
                    OP_LOGE(context_->GetNodeName(), "y shape must be [%ld, %ld], but got %s.", xs.GetDim(0),
                            n / V3_SWIGLU_SPLIT, ShapeToString(ys).c_str()),
                    return false);
        return true;
    }
    auto outputScaleStorage = context_->GetOutputShape(Y_SCALE_INDEX);
    OP_CHECK_IF(
        xStorage == nullptr || weightStorage == nullptr || outputStorage == nullptr || outputScaleStorage == nullptr,
        OP_LOGE(context_->GetNodeName(), "Missing shape (1 means missing): x=%d, weight=%d, y=%d, y_scale=%d.",
                xStorage == nullptr, weightStorage == nullptr, outputStorage == nullptr, outputScaleStorage == nullptr),
        return false);
    const auto& xShape = xStorage->GetOriginShape();
    const auto& weightShape = weightStorage->GetOriginShape();
    const auto& yShape = outputStorage->GetOriginShape();
    const auto& yScaleShape = outputScaleStorage->GetOriginShape();
    OP_CHECK_IF(xShape.GetDimNum() != V3_X_DIM_NUM ||
                    (weightShape.GetDimNum() != 2 && weightShape.GetDimNum() != V3_WEIGHT_VIEW_DIM_NUM) ||
                    yShape.GetDimNum() != V3_OUTPUT_DIM_NUM || yScaleShape.GetDimNum() != V3_OUTPUT_SCALE_DIM_NUM,
                OP_LOGE(context_->GetNodeName(),
                        "Invalid shape rank (expected x=2, weight=3, y=2, y_scale=3; "
                        "got x=%zu, weight=%zu, y=%zu, y_scale=%zu).",
                        xShape.GetDimNum(), weightShape.GetDimNum(), yShape.GetDimNum(), yScaleShape.GetDimNum()),
                return false);
    const int64_t m = xShape.GetDim(0);
    const int64_t n = inputParams_.nSize;
    const int64_t outputN = n / V3_SWIGLU_SPLIT;
    const int64_t outputScaleN = GroupedMatmul::CeilDiv(outputN, V3_MX_GROUP_SIZE);
    OP_CHECK_IF(
        yShape.GetDimNum() != V3_OUTPUT_DIM_NUM || yShape.GetDim(0) != m || yShape.GetDim(OUTPUT_N_DIM) != outputN,
        OP_LOGE(context_->GetNodeName(), "output shape must be [%ld, %ld], but got %s.", m, outputN,
                ShapeToString(yShape).c_str()),
        return false);
    OP_CHECK_IF(yScaleShape.GetDimNum() != V3_OUTPUT_SCALE_DIM_NUM || yScaleShape.GetDim(0) != m ||
                    yScaleShape.GetDim(SCALE_K_GROUP_DIM) != outputScaleN ||
                    yScaleShape.GetDim(SCALE_STORAGE_PAIR_DIM) != V3_MX_SCALE_PAIR,
                OP_LOGE(context_->GetNodeName(), "output_scale shape must be [%ld, %ld, %ld], but got %s.", m,
                        outputScaleN, static_cast<long>(V3_MX_SCALE_PAIR), ShapeToString(yScaleShape).c_str()),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::SetV3MatrixDimensions(const gert::Shape& xShape,
                                                                const gert::Shape& weightShape)
{
    if (xShape.GetDimNum() < V3_X_DIM_NUM || weightShape.GetDimNum() < V3_X_DIM_NUM ||
        (xShape.GetShapeSize() != 0 && weightShape.GetShapeSize() != 0)) {
        return SetMKN(xShape, weightShape);
    }
    // The public V3 API handles empty output before kernel submission. Keep its
    // tiling metadata valid without changing the shared GMM empty-input policy.
    inputParams_.mSize = xShape.GetDim(0);
    inputParams_.kSize = xShape.GetDim(1);
    const size_t rank = weightShape.GetDimNum();
    inputParams_.nSize = weightShape.GetDim(rank - (inputParams_.transB ? 2 : 1));
    return inputParams_.mSize == 0 || inputParams_.nSize == 0;
}

bool GroupedMatmulSwigluQuantV2Tiling950::AnalyzeV3Inputs()
{
    const auto* xStorage = context_->GetInputShape(X_INDEX);
    const auto* groupListStorage = context_->GetInputShape(GROUPLIST_INDEX);
    const auto* weightStorage = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    const auto* weightScaleStorage = context_->GetDynamicInputShape(SCALE_INDEX, 0);
    OP_CHECK_IF(
        xStorage == nullptr || groupListStorage == nullptr || weightStorage == nullptr || weightScaleStorage == nullptr,
        OP_LOGE(context_->GetNodeName(),
                "Missing input shape (1 means missing): x=%d, group_list=%d, weight=%d, weight_scale=%d.",
                xStorage == nullptr, groupListStorage == nullptr, weightStorage == nullptr,
                weightScaleStorage == nullptr),
        return false);
    const bool multi = weightStorage->GetOriginShape().GetDimNum() == 2;
    if (multi) {
        const size_t count = GetDynamicInputCount(context_, WEIGHT_INDEX);
        const gert::Shape* xScale = nullptr;
        OP_CHECK_IF(!GetAndCheckXScaleShape(xScale) || !SetGroupNum(GROUPLIST_INDEX),
                    OP_LOGE(context_->GetNodeName(), "invalid grouped MX metadata"), return false);
        OP_CHECK_IF(count != inputParams_.groupNum || GetDynamicInputCount(context_, SCALE_INDEX) != count,
                    OP_LOGE(context_->GetNodeName(), "per-expert weight and weight_scale counts must equal E"),
                    return false);
        inputParams_.isSingleW = false;
        isMxWeightNzMultiTensor_ = true;
        OP_CHECK_IF(!SetV3MatrixDimensions(xStorage->GetOriginShape(), weightStorage->GetOriginShape()) ||
                        !CheckDims(xStorage->GetOriginShape(), weightStorage->GetOriginShape()) ||
                        !CheckMxPerGroupShape(*xScale, weightScaleStorage->GetOriginShape(), count, true),
                    OP_LOGE(context_->GetNodeName(), "invalid per-expert matrix or scale shape"), return false);
        const int64_t nAlignment = IsFp4(inputParams_.aDtype) ? V3_MXFP8_N_ALIGN * V3_SWIGLU_SPLIT : V3_MXFP8_N_ALIGN;
        OP_CHECK_IF(inputParams_.nSize % nAlignment != 0,
                    OP_LOGE(context_->GetNodeName(), "N must be divisible by %ld", nAlignment), return false);
        for (size_t i = 0; i < count; ++i) {
            const auto* wd = context_->GetDynamicInputDesc(WEIGHT_INDEX, i);
            const auto* sd = context_->GetDynamicInputDesc(SCALE_INDEX, i);
            const auto* ws = context_->GetDynamicInputShape(WEIGHT_INDEX, i);
            OP_CHECK_IF(wd == nullptr || sd == nullptr || ws == nullptr || wd->GetDataType() != inputParams_.bDtype ||
                            sd->GetDataType() != ge::DT_FLOAT8_E8M0 ||
                            ge::GetPrimaryFormat(wd->GetFormat().GetStorageFormat()) != ge::FORMAT_FRACTAL_NZ ||
                            ge::GetPrimaryFormat(sd->GetFormat().GetStorageFormat()) != ge::FORMAT_ND,
                        OP_LOGE(context_->GetNodeName(), "invalid per-expert weight or weight_scale dtype/format"),
                        return false);
            gert::Shape batchedStorage;
            batchedStorage.AppendDim(1);
            for (size_t axis = 0; axis < ws->GetStorageShape().GetDimNum(); ++axis) {
                batchedStorage.AppendDim(ws->GetStorageShape().GetDim(axis));
            }
            OP_CHECK_IF(!CheckV3WeightStorageShape(batchedStorage, 1, inputParams_.kSize, inputParams_.nSize),
                        OP_LOGE(context_->GetNodeName(), "invalid per-expert weight storage"), return false);
        }
        return CheckV3OutputShape() && CheckV3SmoothScale();
    }
    OP_CHECK_IF(GetDynamicInputCount(context_, WEIGHT_INDEX) != V3_SINGLE_TENSOR_COUNT ||
                    GetDynamicInputCount(context_, SCALE_INDEX) != V3_SINGLE_TENSOR_COUNT,
                OP_LOGE(context_->GetNodeName(),
                        "V3 only supports 1 weight and 1 weight_scale tensor, but got weight=%zu, weight_scale=%zu.",
                        GetDynamicInputCount(context_, WEIGHT_INDEX), GetDynamicInputCount(context_, SCALE_INDEX)),
                return false);

    const auto& xShape = xStorage->GetOriginShape();
    const gert::Shape* xScaleShape = nullptr;
    if (!GetAndCheckXScaleShape(xScaleShape)) {
        return false;
    }
    const auto& groupListShape = groupListStorage->GetOriginShape();
    const auto& weightShape = weightStorage->GetOriginShape();
    const auto& weightNzShape = weightStorage->GetStorageShape();
    const auto& weightScaleShape = weightScaleStorage->GetOriginShape();
    if (!SetGroupNum(GROUPLIST_INDEX)) {
        return false;
    }
    OP_CHECK_IF(!SetV3MatrixDimensions(xShape, weightShape),
                OP_LOGE(context_->GetNodeName(), "Cannot derive V3 matrix dimensions from x=%s and weight=%s.",
                        ShapeToString(xShape).c_str(), ShapeToString(weightShape).c_str()),
                return false);
    if (!CheckV3ShapeAndScale(xShape, weightShape, weightNzShape, weightScaleShape, groupListShape)) {
        return false;
    }
    if (!CheckDims(xShape, weightShape)) {
        return false;
    }
    if (!CheckQuantParamsForMXTypeM(*xScaleShape, weightScaleShape)) {
        return false;
    }
    if (!CheckV3OutputShape()) {
        return false;
    }
    if (!CheckV3SmoothScale()) {
        return false;
    }
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3SmoothScale() const
{
    if (!IsV3A8W4()) {
        return true;
    }
    const auto* desc = context_->GetOptionalInputDesc(GroupedMatmulSwigluQuantV2Tiling::SMOOTH_SCALE_INDEX);
    const auto* shape = context_->GetOptionalInputShape(GroupedMatmulSwigluQuantV2Tiling::SMOOTH_SCALE_INDEX);
    if (desc == nullptr && shape == nullptr) {
        return true;
    }
    OP_CHECK_IF(desc == nullptr || shape == nullptr,
                OP_LOGE(context_->GetNodeName(), "smooth_scale descriptor and shape must both be present"),
                return false);
    OP_CHECK_IF(desc->GetDataType() != ge::DT_FLOAT ||
                    ge::GetPrimaryFormat(desc->GetFormat().GetStorageFormat()) != ge::FORMAT_ND,
                OP_LOGE(context_->GetNodeName(), "smooth_scale must be FP32 ND, but got dtype=%s, format=%d.",
                        ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                        static_cast<int>(ge::GetPrimaryFormat(desc->GetFormat().GetStorageFormat()))),
                return false);
    const auto& dims = shape->GetOriginShape();
    OP_CHECK_IF(
        dims.GetDimNum() != V3_OUTPUT_DIM_NUM || dims.GetDim(0) != inputParams_.groupNum ||
            dims.GetDim(OUTPUT_N_DIM) != inputParams_.nSize / V3_SWIGLU_SPLIT || shape->GetStorageShape() != dims,
        OP_LOGE(context_->GetNodeName(), "smooth_scale must have shape [%lu, %lu], but got origin=%s, storage=%s.",
                static_cast<unsigned long>(inputParams_.groupNum),
                static_cast<unsigned long>(inputParams_.nSize / V3_SWIGLU_SPLIT), ShapeToString(dims).c_str(),
                ShapeToString(shape->GetStorageShape()).c_str()),
        return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::IsTensorApiCapable() const
{
    const bool isV3A8W4 = IsV3A8W4();
    const auto* info = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
    const uint64_t coreRatio = info != nullptr && info->npuArch_ == static_cast<int32_t>(NpuArch::DAV_9201) ?
                                   1UL :
                                   GroupedMatmulSwigluQuantTensorApiTiling::AIC_AIV_CORE_RATIO;
    if (isV3A8W4 || (IsSplitSwigluMode() && IsMxFp4WeightNz())) {
        namespace TensorApiTiling = GroupedMatmulSwigluQuantTensorApiTiling;
        return aicoreParams_.l1Size != 0 && aicoreParams_.l0cSize != 0 && aicoreParams_.aicNum != 0 &&
               (isV3A8W4 || aivNum_ != 0) && aivNum_ == coreRatio * aicoreParams_.aicNum &&
               inputParams_.nSize % TensorApiTiling::FP8_N_ALIGN == 0 &&
               inputParams_.kSize % TensorApiTiling::K_ALIGN == 0;
    }
    // Match V2 BasicApiTiling950::IsCapable after the V3-specific FP8/NZ,
    // single-tensor and MX scale shape checks above.
    if (aicoreParams_.l1Size == 0 || aicoreParams_.l0cSize == 0 || aivNum_ == 0 || inputParams_.groupNum == 0UL) {
        return false;
    }
    const uint64_t averageM = inputParams_.mSize / inputParams_.groupNum;
    bool capable = false;
    if (npuArch_ == NpuArch::DAV_9201 && IsSplitSwigluMode() && !inputParams_.transB) {
        namespace TensorApiTiling = GroupedMatmulSwigluQuantTensorApiTiling;
        capable = aicoreParams_.aicNum != 0UL && aivNum_ == coreRatio * aicoreParams_.aicNum &&
                  averageM > TensorApiTiling::TRANS_B_M_PER_GROUP_LOWER_LIMIT &&
                  static_cast<uint64_t>(inputParams_.mSize) > TensorApiTiling::NOT_TRANS_B_M_LOWER_LIMIT &&
                  static_cast<uint64_t>(inputParams_.nSize) % TensorApiTiling::FP8_N_ALIGN == 0UL &&
                  static_cast<uint64_t>(inputParams_.kSize) > TensorApiTiling::K_LOWER_LIMIT &&
                  static_cast<uint64_t>(inputParams_.kSize) % TensorApiTiling::K_ALIGN == 0UL;
    } else {
        capable = GroupedMatmulSwigluQuantTensorApiTiling::IsShapeAndPlatformCapable(
            {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum, aicoreParams_.aicNum,
             aivNum_, inputParams_.transB, true, coreRatio});
    }
    OP_LOGD(context_->GetNodeName(),
            "Split SwiGLU tiling conditions: M=%lu, N=%lu, K=%lu, groups=%lu, averageM=%lu, "
            "transB=%d, cores=%lu:%u, capable=%d",
            inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, inputParams_.groupNum, averageM,
            inputParams_.transB, aicoreParams_.aicNum, aivNum_, capable);
    return capable;
}

void GroupedMatmulSwigluQuantV2Tiling950::FillA8W4MatmulTiling()
{
    // The full 256-row epilogue requires the DAV9201 UB capacity.
    if (npuArch_ != NpuArch::DAV_9201) {
        basicTiling_.baseM = GroupedMatmulSwigluQuantTensorApiTiling::BASE_M;
        basicTiling_.baseN = GroupedMatmulSwigluQuantTensorApiTiling::BASE_N;
        basicTiling_.baseK = GroupedMatmulSwigluQuantTensorApiTiling::K_ALIGN;
        basicTiling_.stepKa = 1;
        basicTiling_.stepKb = 1;
        basicTiling_.dbL0c = 1;
        GroupedMatmulSwigluQuantTensorApiTiling::FillMatmulTiling(tensorApiTilingData_.mmTilingData, inputParams_,
                                                                  basicTiling_, 1, 1);
        return;
    }
    // Native TensorAPI A8W4 V3: AIC decodes packed FP4 weights through the MX cube path.
    // On DAV9201 (AIC:AIV = 1:1) the fast epilogue holds one AIV tile in UB, so
    // baseM * baseN (single-side output tile) must not exceed MAX_SINGLE_MN = 32768.
    constexpr uint64_t baseM = 256UL;
    constexpr uint64_t baseN = 128UL;
    basicTiling_.baseM = baseM;
    basicTiling_.baseN = baseN;
    basicTiling_.baseK = GroupedMatmulSwigluQuantTensorApiTiling::K_ALIGN;
    constexpr uint64_t kL1Steps = 4UL;
    basicTiling_.stepKa = kL1Steps;
    basicTiling_.stepKb = kL1Steps;
    // Double-buffer L0C when one concat-N tile fits in half of L0C (128 KiB).
    constexpr uint64_t halfL0cBytes = 128UL * 1024UL;
    basicTiling_.dbL0c = (baseM * 2UL * baseN * sizeof(float) <= halfL0cBytes) ? 2UL : 1UL;
    constexpr uint64_t scaleL1Factor = 8UL;
    // Match the V2 ASW MX scale window (4096 K) so scale tiles are not reloaded every
    // 512-K L1 strip: 8 * stepKa(4) * baseK(128) = 4096. The concat L1 layout still fits
    // (192 KiB A+B data + 64 KiB scales = 256 KiB per L1 half).
    GroupedMatmulSwigluQuantTensorApiTiling::FillMatmulTiling(tensorApiTilingData_.mmTilingData, inputParams_,
                                                              basicTiling_, scaleL1Factor, scaleL1Factor);
}

void GroupedMatmulSwigluQuantV2Tiling950::FillLegacyMatmulTiling()
{
    constexpr uint32_t DOUBLE_BUFFER_ENABLED = 2;
    tilingData_.mmTilingData.set_M(inputParams_.mSize);
    tilingData_.mmTilingData.set_N(inputParams_.nSize);
    tilingData_.mmTilingData.set_Ka(inputParams_.kSize);
    tilingData_.mmTilingData.set_Kb(inputParams_.kSize);
    tilingData_.mmTilingData.set_usedCoreNum(aicoreParams_.aicNum);
    tilingData_.mmTilingData.set_baseM(basicTiling_.baseM);
    tilingData_.mmTilingData.set_baseN(basicTiling_.baseN);
    tilingData_.mmTilingData.set_baseK(basicTiling_.baseK);
    tilingData_.mmTilingData.set_singleCoreM(basicTiling_.baseM);
    tilingData_.mmTilingData.set_singleCoreN(basicTiling_.singleCoreN);
    tilingData_.mmTilingData.set_singleCoreK(basicTiling_.singleCoreK);
    tilingData_.mmTilingData.set_depthA1(basicTiling_.depthA1);
    tilingData_.mmTilingData.set_depthB1(basicTiling_.depthB1);
    tilingData_.mmTilingData.set_stepM(basicTiling_.stepM);
    tilingData_.mmTilingData.set_stepN(basicTiling_.stepN);
    tilingData_.mmTilingData.set_stepKa(basicTiling_.stepKa);
    tilingData_.mmTilingData.set_stepKb(basicTiling_.stepKb);
    tilingData_.mmTilingData.set_isBias(inputParams_.hasBias ? 1 : 0);
    tilingData_.mmTilingData.set_iterateOrder(basicTiling_.iterateOrder);
    tilingData_.mmTilingData.set_dbL0A(DOUBLE_BUFFER_ENABLED); // db switch, 1: off, 2: on
    tilingData_.mmTilingData.set_dbL0B(DOUBLE_BUFFER_ENABLED); // db switch, 1: off, 2: on
    tilingData_.mmTilingData.set_dbL0C(basicTiling_.dbL0c);
    if (inputParams_.bQuantMode == optiling::QuantMode::MX_PERGROUP_MODE) {
        if (IsSplitSwigluMode() ||
            (basicTiling_.scaleFactorA >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorA <= SCALER_FACTOR_MAX &&
             basicTiling_.scaleFactorB >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorB <= SCALER_FACTOR_MAX)) {
            tilingData_.mmTilingData.set_mxTypePara(
                (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_N_BIT) + (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_M_BIT) +
                (basicTiling_.scaleFactorB << SCALER_FACTOR_B_BIT) + basicTiling_.scaleFactorA);
        } else {
            tilingData_.mmTilingData.set_mxTypePara(
                (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_N_BIT) + (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_M_BIT) +
                (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_B_BIT) + SCALER_FACTOR_DEFAULT);
        }
    }
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3Attrs(int64_t quantDtype, bool transposeWeight, int64_t groupListType,
                                                       int64_t swigluMode, const char* roundMode, int64_t scaleAlg,
                                                       float dstTypeMax) const
{
    OP_CHECK_IF(IsV3A8W4() && !transposeWeight,
                OP_LOGE(context_->GetNodeName(), "MX A8W4 requires non-transposed x and transposed WeightNZ"),
                return false);

    OP_CHECK_IF(
        groupListType != GroupedMatmul::GROUPLIST_TYPE_CUMSUM && groupListType != GroupedMatmul::GROUPLIST_TYPE_COUNT,
        OP_LOGE(context_->GetNodeName(), "group_list_type must be 0 or 1, but got %ld", groupListType), return false);
    OP_CHECK_IF(quantDtype != static_cast<int64_t>(inputParams_.outDataDtype),
                OP_LOGE(context_->GetNodeName(), "quant_dtype=%ld must match FP8 output dtype=%ld.", quantDtype,
                        static_cast<long>(inputParams_.outDataDtype)),
                return false);
    OP_CHECK_IF(swigluMode != 0 && swigluMode != V3_SWIGLU_MODE,
                OP_LOGE(context_->GetNodeName(), "swiglu_mode only supports 0 or 2, but got %ld", swigluMode),
                return false);
    OP_CHECK_IF(IsV3A8W4() && swigluMode != V3_SWIGLU_MODE,
                OP_LOGE(context_->GetNodeName(), "A8W4 V3 requires swiglu_mode=2, but got %ld.", swigluMode),
                return false);
    if (swigluMode == V3_SWIGLU_MODE) {
        OP_CHECK_IF(!std::isfinite(swigluParams_.gluAlpha) || !std::isfinite(swigluParams_.gluBias),
                    OP_LOGE(context_->GetNodeName(),
                            "glu_alpha and glu_bias must be finite, but got glu_alpha=%f, glu_bias=%f.",
                            swigluParams_.gluAlpha, swigluParams_.gluBias),
                    return false);
        OP_CHECK_IF(
            (!std::isfinite(swigluParams_.clampLimit) || swigluParams_.clampLimit <= 0.0F),
            OP_LOGE(context_->GetNodeName(), "clamp_limit must be finite and positive for swiglu_mode 2, but got %f.",
                    swigluParams_.clampLimit),
            return false);
    }
    OP_CHECK_IF(std::string(roundMode) != V3_DEFAULT_ROUND_MODE,
                OP_LOGE(context_->GetNodeName(), "round_mode must be rint, but got %s", roundMode), return false);
    OP_CHECK_IF(scaleAlg != V3_SCALE_ALG_OCP && scaleAlg != V3_SCALE_ALG_CUBLAS,
                OP_LOGE(context_->GetNodeName(),
                        "scale_alg must be 0 or 1 for the MX quantized output path, but got %ld", scaleAlg),
                return false);
    OP_CHECK_IF(!std::isfinite(dstTypeMax) || dstTypeMax != V3_DEFAULT_DST_TYPE_MAX,
                OP_LOGE(context_->GetNodeName(), "MX quantized output requires dst_type_max=0, but got %g.",
                        static_cast<double>(dstTypeMax)),
                return false);

    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3DtypeAndFormat() const
{
    const auto* groupListDesc = context_->GetInputDesc(GROUPLIST_INDEX);
    const auto* xScaleDesc = context_->GetInputDesc(PER_TOKEN_SCALE_INDEX);
    const auto* yScaleDesc = context_->GetOutputDesc(Y_SCALE_INDEX);
    const bool isMxfp8 = inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN && inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN;
    const bool isMxfp4A4W4 = IsFp4Input();
    const bool isMxfp8A8W4 = IsV3A8W4();
    OP_CHECK_IF(!isMxfp8 && !isMxfp4A4W4 && !isMxfp8A8W4,
                OP_LOGE(context_->GetNodeName(),
                        "V3 requires E4M3/E4M3, E4M3/E2M1 or FP4/FP4 (E2M1 or E1M2) inputs, but x=%s and weight=%s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.scaleDtype != ge::DT_FLOAT8_E8M0 || inputParams_.perTokenScaleDtype != ge::DT_FLOAT8_E8M0,
                OP_LOGE(context_->GetNodeName(), "x_scale and weight_scale must be FLOAT8_E8M0, but got %s and %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str(),
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                return false);
    OP_CHECK_IF(groupListDesc->GetDataType() != ge::DT_INT64,
                OP_LOGE(context_->GetNodeName(), "group_list must be INT64, but is %s.",
                        ge::TypeUtils::DataTypeToSerialString(groupListDesc->GetDataType()).c_str()),
                return false);
    OP_CHECK_IF(inputParams_.outScaleDtype != ge::DT_FLOAT8_E8M0,
                OP_LOGE(context_->GetNodeName(), "V3 internal output scale must be FLOAT8_E8M0, but is %s.",
                        ge::TypeUtils::DataTypeToSerialString(inputParams_.outScaleDtype).c_str()),
                return false);
    OP_CHECK_IF(
        ((isMxfp8 || isMxfp8A8W4) && inputParams_.outDataDtype != ge::DT_FLOAT8_E4M3FN) ||
            (isMxfp4A4W4 && !(activation_ && inputParams_.outDataDtype == ge::DT_BF16) &&
             inputParams_.outDataDtype != ge::DT_FLOAT8_E4M3FN && !IsFp4(inputParams_.outDataDtype)),
        OP_LOGE(context_->GetNodeName(),
                "V3 requires FLOAT8_E4M3FN output for MXFP8, or FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN output for "
                "MXFP4 (also BF16 with activation). Actual output dtype=%s.",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.outDataDtype).c_str()),
        return false);
    OP_CHECK_IF(
        inputParams_.aFormat != ge::FORMAT_ND || inputParams_.bFormat != ge::FORMAT_FRACTAL_NZ ||
            inputParams_.scaleFormat != ge::FORMAT_ND || inputParams_.cFormat != ge::FORMAT_ND ||
            static_cast<ge::Format>(ge::GetPrimaryFormat(groupListDesc->GetFormat().GetStorageFormat())) !=
                ge::FORMAT_ND ||
            !IsDenseFormat(static_cast<ge::Format>(ge::GetPrimaryFormat(xScaleDesc->GetFormat().GetStorageFormat()))) ||
            (!activation_ &&
             !IsDenseFormat(static_cast<ge::Format>(ge::GetPrimaryFormat(yScaleDesc->GetFormat().GetStorageFormat())))),
        OP_LOGE(context_->GetNodeName(),
                "V3 requires ND x, weight_scale, group_list and y, dense x_scale and required y_scale, "
                "and FRACTAL_NZ weight. Actual formats: x=%d, weight_scale=%d, group_list=%d, y=%d, "
                "x_scale=%d, y_scale=%d, weight=%d.",
                static_cast<int>(inputParams_.aFormat), static_cast<int>(inputParams_.scaleFormat),
                ge::GetPrimaryFormat(groupListDesc->GetFormat().GetStorageFormat()),
                static_cast<int>(inputParams_.cFormat),
                ge::GetPrimaryFormat(xScaleDesc->GetFormat().GetStorageFormat()),
                activation_ ? -1 : ge::GetPrimaryFormat(yScaleDesc->GetFormat().GetStorageFormat()),
                static_cast<int>(inputParams_.bFormat)),
        return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3WeightStorageShape(const gert::Shape& weightStorageShape, int64_t e,
                                                                    int64_t k, int64_t n) const
{
    const int64_t nzC0Size = IsFp4(inputParams_.bDtype) ? B4_NZ_C0_SIZE : V3_NZ_C0_SIZE_B8;
    // FRACTAL_NZ uses C0=32 for FP8 and C0=64 for FP4. Non-transposed
    // (E, K, N) views use storage (E, ceil(N/C0), ceil(K/16), 16, C0).
    const int64_t expectedStorageDim1 =
        inputParams_.transB ? GroupedMatmul::CeilDiv(k, nzC0Size) : GroupedMatmul::CeilDiv(n, nzC0Size);
    const int64_t expectedStorageDim2 =
        inputParams_.transB ? GroupedMatmul::CeilDiv(n, V3_NZ_K0_SIZE) : GroupedMatmul::CeilDiv(k, V3_NZ_K0_SIZE);
    OP_CHECK_IF(weightStorageShape.GetDimNum() != V3_WEIGHT_STORAGE_DIM_NUM || weightStorageShape.GetDim(0) != e ||
                    weightStorageShape.GetDim(BATCHED_MATRIX_ROW_DIM) != expectedStorageDim1 ||
                    weightStorageShape.GetDim(BATCHED_MATRIX_COLUMN_DIM) != expectedStorageDim2 ||
                    weightStorageShape.GetDim(NZ_K0_DIM) != V3_NZ_K0_SIZE ||
                    weightStorageShape.GetDim(NZ_C0_DIM) != nzC0Size,
                OP_LOGE(context_->GetNodeName(),
                        "weight storage shape must be [%ld, %ld, %ld, %ld, %ld], but is %s (transposeWeight=%d).", e,
                        expectedStorageDim1, expectedStorageDim2, static_cast<long>(V3_NZ_K0_SIZE), nzC0Size,
                        Ops::Base::ToString(weightStorageShape).c_str(), inputParams_.transB),
                return false);
    return true;
}

bool GroupedMatmulSwigluQuantV2Tiling950::CheckV3WeightScaleShape(const gert::Shape& weightScaleShape, int64_t e,
                                                                  int64_t kScale, int64_t n) const
{
    // x_scale shape and the common MX scale dimensions are checked by the V2/GMM helper.
    OP_CHECK_IF(
        weightScaleShape.GetDimNum() != V3_WEIGHT_SCALE_DIM_NUM,
        OP_LOGE(context_->GetNodeName(), "weight_scale rank must be 4, but is %zu.", weightScaleShape.GetDimNum()),
        return false);
    const int64_t weightScaleN = inputParams_.transB ? weightScaleShape.GetDim(BATCHED_MATRIX_ROW_DIM) :
                                                       weightScaleShape.GetDim(BATCHED_MATRIX_COLUMN_DIM);
    const int64_t weightScaleK = inputParams_.transB ? weightScaleShape.GetDim(BATCHED_MATRIX_COLUMN_DIM) :
                                                       weightScaleShape.GetDim(BATCHED_MATRIX_ROW_DIM);
    OP_CHECK_IF(
        weightScaleShape.GetDimNum() != V3_WEIGHT_SCALE_DIM_NUM || weightScaleShape.GetDim(0) != e ||
            weightScaleN != n || weightScaleK != kScale || weightScaleShape.GetDim(SCALE_PAIR_DIM) != V3_MX_SCALE_PAIR,
        OP_LOGE(context_->GetNodeName(),
                "weight_scale shape must be [%ld, %ld, %ld, %ld], but is %s (transposeWeight=%d).", e,
                inputParams_.transB ? n : kScale, inputParams_.transB ? kScale : n, static_cast<long>(V3_MX_SCALE_PAIR),
                Ops::Base::ToString(weightScaleShape).c_str(), inputParams_.transB),
        return false);
    return true;
}

} // namespace optiling
