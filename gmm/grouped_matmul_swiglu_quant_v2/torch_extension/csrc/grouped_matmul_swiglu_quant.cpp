// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <torch/extension.h>

#include <c10/core/DeviceGuard.h>

#include <string>
#include <tuple>
#include <vector>

#include "aclnn_common.h"

namespace op_api {
namespace {
constexpr int64_t kCeilDivAdjustment = 1;
constexpr int64_t kWeightScaleRank = 4;
constexpr int64_t kSwigluSplitFactor = 2;
constexpr int64_t kMxScalePairSize = 2;
constexpr int64_t kMxQuantMode = 2;
constexpr int64_t kDim0 = 0;
constexpr int64_t kDim1 = 1;
constexpr int64_t kDim2 = 2;
constexpr int64_t kMxGroupSize = 64;
constexpr int64_t kGeDtypeBf16 = 27;
constexpr int64_t kGeDtypeFloat8E4M3Fn = 36;
constexpr int64_t kGeDtypeFloat8E8M0 = 37;
constexpr int64_t kAclDtypeOffset = 256;
constexpr double kDefaultClampLimit = 7.0;
constexpr double kDefaultGluAlpha = 1.702;
constexpr double kDefaultGluBias = 1.0;

int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return (value + divisor - kCeilDivAdjustment) / divisor;
}

int64_t NormalizeGeDtype(int64_t dtype)
{
    if (dtype == kGeDtypeBf16 || dtype == kGeDtypeFloat8E4M3Fn || dtype == kGeDtypeFloat8E8M0) {
        return dtype;
    }
    if (dtype >= kAclDtypeOffset) {
        return dtype - kAclDtypeOffset;
    }
    if (dtype == static_cast<int64_t>(at::ScalarType::BFloat16)) {
        return kGeDtypeBf16;
    }
    if (dtype == static_cast<int64_t>(at::ScalarType::Float8_e4m3fn)) {
        return kGeDtypeFloat8E4M3Fn;
    }
    return dtype;
}

aclDataType GetAclDtypeFromValue(int64_t dtype)
{
    const int64_t geDtype = NormalizeGeDtype(dtype);
    if (geDtype == kGeDtypeFloat8E4M3Fn || geDtype == kGeDtypeFloat8E8M0) {
        return static_cast<aclDataType>(geDtype);
    }
    return GetAclDataType(dtype);
}

aclDataType GetTensorAclDtype(const c10::optional<int64_t>& dtype, const at::Tensor& tensor, const char* name)
{
    const aclDataType storageDtype = ConvertToAclDataType(tensor.scalar_type());
    // TensorWrapper changes the descriptor, not the underlying storage. Do not
    // let a dtype override hide an incompatible tensor from the ACLNN checks.
    TORCH_CHECK(!dtype.has_value() || GetAclDtypeFromValue(dtype.value()) == storageDtype, name,
                "_dtype must match the actual tensor dtype.");
    return storageDtype;
}

aclDataType GetMxScaleAclDtype(const c10::optional<int64_t>& dtype, const at::Tensor& tensor, const char* name)
{
    // E8M0 is reinterpreted from its raw bytes, not converted numerically. Native
    // float8_e8m0fnu as well as signed/unsigned byte storage preserve that bit pattern.
    TORCH_CHECK(tensor.defined(), name, " must be defined.");
    TORCH_CHECK(tensor.scalar_type() == at::ScalarType::Char || tensor.scalar_type() == at::ScalarType::Byte ||
                    tensor.scalar_type() == at::ScalarType::Float8_e8m0fnu,
                name, " must use torch_npu.float8_e8m0fnu, torch.int8, or torch.uint8 storage.");
    TORCH_CHECK(!dtype.has_value() || GetAclDtypeFromValue(dtype.value()) == ACL_FLOAT8_E8M0, name,
                "_dtype must describe the E8M0 byte storage.");
    return ACL_FLOAT8_E8M0;
}

void CheckListForIndexing(const std::vector<at::Tensor>& tensors, const char* name)
{
    // ACLNN validates the supported TensorList cardinality. The wrapper only
    // needs its first tensor to infer the descriptor and output shape safely.
    TORCH_CHECK(!tensors.empty(), name, " must not be empty.");
    TORCH_CHECK(tensors[0].defined(), name, "[0] must be defined.");
}

int64_t InferLogicalN(const at::Tensor& weightScale, const at::Tensor& x, bool isA8W4)
{
    if (!isA8W4 && weightScale.dim() == kWeightScaleRank - 1) {
        return weightScale.size(kDim1);
    }
    TORCH_CHECK(weightScale.dim() == kWeightScaleRank, "weight_scale[0] must be 4D in the V3 MX scenario, but got ",
                weightScale.dim(), ".");
    if (isA8W4) {
        TORCH_CHECK(x.dim() == kDim2, "MX A8W4 requires 2D x.");
        const int64_t kGroups = CeilDiv(x.size(kDim1), kMxGroupSize);
        TORCH_CHECK(weightScale.size(kDim1) == kGroups || weightScale.size(kDim2) == kGroups,
                    "MX A8W4 weight_scale must have a ceil(K/64) axis.");
        return weightScale.size(weightScale.size(kDim1) == kGroups ? kDim2 : kDim1);
    }
    // Both the non-transposed scale and the view produced by
    // weightScaleSource.transpose(-3, -2) are [E, ceil(K / 64), N, 2].
    return weightScale.size(kDim2);
}

void CheckBridgeInputs(const at::Tensor& x, const std::vector<at::Tensor>& weight,
                       const std::vector<at::Tensor>& weightScale, const c10::optional<int64_t>& swigluMode,
                       const c10::optional<std::vector<at::Tensor>>& bias, const std::string& roundMode)
{
    CheckListForIndexing(weight, "weight");
    CheckListForIndexing(weightScale, "weight_scale");
    TORCH_CHECK(x.defined() && x.dim() > kDim0, "x must be defined and have a dimension for output shape inference.");
    TORCH_CHECK(swigluMode.has_value(), "swiglu_mode must be specified; use torch_npu for legacy V2 calls.");
    // The Torch schema has a TensorList bias, while ACLNN takes one Tensor.
    // Keep the empty-list bridge explicit instead of silently discarding input.
    TORCH_CHECK(!bias.has_value() || bias->empty(), "The V3 wrapper requires an empty bias TensorList.");
    TORCH_CHECK(swigluMode.value() == 2, "The V3 Torch wrapper only supports swiglu_mode=2.");
    // ACLNN takes a C string: reject embedded NUL bytes instead of silently
    // validating only the prefix of the Python/std::string value.
    TORCH_CHECK(roundMode.find('\0') == std::string::npos, "round_mode must not contain embedded NUL bytes.");
}

bool IsNativeFp4Type(at::ScalarType scalarType)
{
    // Torch 2.7 has no native FP4 enum. Its stable type name also supports
    // newer Torch builds without referencing an unavailable enum member.
    return std::string(c10::toString(scalarType)) == "Float4_e2m1fn_x2";
}

aclDataType GetFp4AclDtype(const at::Tensor& tensor, const char* name, const c10::optional<int64_t>& dtype)
{
    const auto storageType = tensor.scalar_type();
    TORCH_CHECK(
        IsNativeFp4Type(storageType) || storageType == at::ScalarType::Byte || storageType == at::ScalarType::Char,
        name, " must use native packed FP4 or int8/uint8 packed storage.");
    // The common converter expands packed shape/strides and NZ C0 exactly once.
    return dtype.has_value() ? GetAclDtypeFromValue(dtype.value()) : ACL_FLOAT4_E2M1;
}

bool IsFp4Input(const at::Tensor& tensor, const c10::optional<int64_t>& dtype)
{
    return dtype.has_value() ? (GetAclDtypeFromValue(dtype.value()) == ACL_FLOAT4_E2M1 ||
                                GetAclDtypeFromValue(dtype.value()) == ACL_FLOAT4_E1M2) :
                               IsNativeFp4Type(tensor.scalar_type());
}

aclDataType GetOutputDtype(const c10::optional<int64_t>& quantDtype, bool isA4W4)
{
    const auto dtype =
        quantDtype.has_value() ? static_cast<aclDataType>(NormalizeGeDtype(quantDtype.value())) : ACL_FLOAT8_E4M3FN;
    TORCH_CHECK(dtype == ACL_FLOAT8_E4M3FN || (isA4W4 && (dtype == ACL_FLOAT4_E2M1 || dtype == ACL_FLOAT4_E1M2)),
                "MXFP4 supports FLOAT4_E2M1, FLOAT4_E1M2 or FLOAT8_E4M3FN output; MXFP8 supports FLOAT8_E4M3FN.");
    return dtype;
}

std::tuple<at::Tensor, at::Tensor> AllocateOutputs(const at::Tensor& x, int64_t m, int64_t n, aclDataType outputDtype)
{
    at::Tensor output;
    at::Tensor outputScale;
    {
        const c10::OptionalDeviceGuard deviceGuard(c10::Device(x.device()));
        const bool packedFp4 = outputDtype == ACL_FLOAT4_E2M1 || outputDtype == ACL_FLOAT4_E1M2;
        const int64_t outputColumns = n / (kSwigluSplitFactor * (packedFp4 ? 2 : 1));
        const auto storageDtype =
            outputDtype == ACL_FLOAT8_E4M3FN ? at::ScalarType::Float8_e4m3fn : at::ScalarType::Byte;
        output = at::empty({m, outputColumns}, x.options().dtype(storageDtype));
        // The MXFP8 kernel clears scale rows outside group_list.
        // For MX A8W4, only scale rows covered by group_list have defined values.
        outputScale = at::empty({m, CeilDiv(n / kSwigluSplitFactor, kMxGroupSize), kMxScalePairSize},
                                x.options().dtype(at::ScalarType::Byte))
                          .view(at::ScalarType::Float8_e8m0fnu);
    }

    return std::tie(output, outputScale);
}

struct QuantAttrs {
    int64_t dequantModeValue;
    int64_t dequantDtypeValue;
    int64_t quantModeValue;
    int64_t groupListTypeValue;
    int64_t swigluModeValue;
    double clampLimitArg;
    double gluAlphaArg;
    double gluBiasArg;
    int64_t scaleAlgValue;
    double dstTypeMaxArg;
};

QuantAttrs MakeQuantAttrs(c10::optional<int64_t> dequantMode, c10::optional<int64_t> dequantDtype,
                          c10::optional<int64_t> quantMode, c10::optional<int64_t> groupListType,
                          c10::optional<int64_t> swigluMode, c10::optional<double> clampLimit,
                          c10::optional<double> gluAlpha, c10::optional<double> gluBias, int64_t scaleAlg,
                          double dstTypeMax)
{
    int64_t dtype = dequantDtype.value_or(static_cast<int64_t>(ACL_FLOAT));
    if (dtype == static_cast<int64_t>(at::ScalarType::Float)) {
        dtype = static_cast<int64_t>(ACL_FLOAT);
    }
    return {dequantMode.value_or(kMxQuantMode),
            dtype,
            quantMode.value_or(kMxQuantMode),
            groupListType.value_or(0),
            swigluMode.value(),
            clampLimit.value_or(kDefaultClampLimit),
            gluAlpha.value_or(kDefaultGluAlpha),
            gluBias.value_or(kDefaultGluBias),
            scaleAlg,
            dstTypeMax};
}

void LaunchQuant(const at::Tensor& x, const std::vector<at::Tensor>& weight, const std::vector<at::Tensor>& weightScale,
                 const at::Tensor& xScale, const at::Tensor& groupList, const c10::optional<at::Tensor>& smoothScale,
                 const c10::optional<std::vector<at::Tensor>>& weightAssistMatrix,
                 const c10::optional<std::vector<int64_t>>& tuningConfig, const std::string& roundMode,
                 aclDataType xAclDtype, aclDataType weightAclDtype, aclDataType weightScaleAclDtype,
                 aclDataType xScaleAclDtype, aclDataType outputAclDtype, bool isA8W4, at::Tensor& output,
                 at::Tensor& outputScale, QuantAttrs attrs)
{
    at::TensorList weightRef = weight;
    at::TensorList weightScaleRef = weightScale;
    const std::vector<at::Tensor> emptyAssist;
    const std::vector<at::Tensor>& assist = weightAssistMatrix.has_value() ? weightAssistMatrix.value() : emptyAssist;
    at::TensorList assistRef = assist;
    const at::Tensor biasRef = at::Tensor();
    const at::Tensor smoothScaleRef = smoothScale.value_or(at::Tensor());
    c10::optional<at::IntArrayRef> tuningConfigRef = c10::nullopt;
    if (tuningConfig.has_value()) {
        tuningConfigRef = at::IntArrayRef(tuningConfig.value());
    }

    const at::Tensor xScaleForOp = isA8W4 ? xScale.contiguous() : xScale;
    TensorWrapper xWrapper = {x, xAclDtype};
    TensorListWrapper weightWrapper = {weightRef, weightAclDtype};
    TensorListWrapper weightScaleWrapper = {weightScaleRef, weightScaleAclDtype};
    TensorWrapper xScaleWrapper = {xScaleForOp, xScaleAclDtype};
    TensorWrapper outputWrapper = {output, outputAclDtype};
    TensorWrapper outputScaleWrapper = {outputScale, outputAclDtype == cann_ops_transformer::ACL_HIFLOAT4 ?
                                                         cann_ops_transformer::ACL_HIFLOAT4_SCALE :
                                                         ACL_FLOAT8_E8M0};
    const char* roundModePtr = roundMode.c_str();
    ACLNN_CMD(aclnnGroupedMatmulSwigluQuantWeightNzV3, xWrapper, weightWrapper, weightScaleWrapper, assistRef, biasRef,
              xScaleWrapper, smoothScaleRef, groupList, attrs.dequantModeValue, attrs.dequantDtypeValue,
              attrs.quantModeValue, attrs.groupListTypeValue, tuningConfigRef, attrs.swigluModeValue,
              attrs.clampLimitArg, attrs.gluAlphaArg, attrs.gluBiasArg, roundModePtr, attrs.scaleAlgValue,
              attrs.dstTypeMaxArg, outputWrapper, outputScaleWrapper);
}

} // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>> grouped_matmul_swiglu_quant(
    const at::Tensor& x, const std::vector<at::Tensor>& weight, const std::vector<at::Tensor>& weightScale,
    const at::Tensor& xScale, const at::Tensor& groupList, const c10::optional<at::Tensor>& smoothScale,
    const c10::optional<std::vector<at::Tensor>>& weightAssistMatrix,
    const c10::optional<std::vector<at::Tensor>>& bias, c10::optional<int64_t> dequantMode,
    c10::optional<int64_t> dequantDtype, c10::optional<int64_t> quantMode, c10::optional<int64_t> quantDtype,
    c10::optional<int64_t> groupListType, const c10::optional<std::vector<int64_t>>& tuningConfig,
    c10::optional<int64_t> xDtype, c10::optional<int64_t> weightDtype, c10::optional<int64_t> weightScaleDtype,
    c10::optional<int64_t> xScaleDtype, c10::optional<int64_t> swigluMode, c10::optional<double> clampLimit,
    c10::optional<double> gluAlpha, c10::optional<double> gluBias, const std::string& roundMode, int64_t scaleAlg,
    double dstTypeMax)
{
    CheckBridgeInputs(x, weight, weightScale, swigluMode, bias, roundMode);
    // HIF4 uses explicit ACL descriptor IDs over packed uint8 / int32 storage.
    // Guard only descriptor storage dtypes and output allocation here; ACLNN
    // validates scenario rules (modes, scale_alg, smooth_scale, transpose, shapes, group_list).
    const bool hifX = xDtype.has_value() && NormalizeGeDtype(*xDtype) == cann_ops_transformer::ACL_HIFLOAT4;
    const bool hifW = weightDtype.has_value() && NormalizeGeDtype(*weightDtype) == cann_ops_transformer::ACL_HIFLOAT4;
    if (hifX || hifW) {
        TORCH_CHECK(hifW, "HIF4 weight_dtype is required when using HIFLOAT4.");
        const auto& ws = weightScale[0];
        TORCH_CHECK(ws.dim() == kWeightScaleRank, "weight_scale[0] must be 4D in the V3 HIF4 scenario, but got ",
                    ws.dim(), ".");
        TORCH_CHECK(
            weight[0].scalar_type() == at::ScalarType::Byte && (!hifX || x.scalar_type() == at::ScalarType::Byte),
            "HIF4 requires packed torch.uint8 storage.");
        const auto xType = hifX ? cann_ops_transformer::ACL_HIFLOAT4 : GetTensorAclDtype(xDtype, x, "x");
        const auto outType = hifX ? cann_ops_transformer::ACL_HIFLOAT4 : ACL_FLOAT8_E4M3FN;
        TORCH_CHECK(!quantDtype.has_value() || NormalizeGeDtype(*quantDtype) == outType,
                    "HIF4 output dtype must match the input combination.");
        TORCH_CHECK(ws.scalar_type() == at::ScalarType::Int,
                    "HIF4 weight_scale requires int32 HIFLOAT4_SCALE storage.");
        TORCH_CHECK(!weightScaleDtype.has_value() ||
                        NormalizeGeDtype(*weightScaleDtype) == cann_ops_transformer::ACL_HIFLOAT4_SCALE,
                    "weight_scale_dtype must be HIFLOAT4_SCALE.");
        aclDataType xsType = ACL_FLOAT8_E8M0;
        if (hifX) {
            TORCH_CHECK(xScale.defined() && xScale.scalar_type() == at::ScalarType::Int &&
                            (!xScaleDtype.has_value() ||
                             NormalizeGeDtype(*xScaleDtype) == cann_ops_transformer::ACL_HIFLOAT4_SCALE),
                        "Dual HIF4 x_scale requires int32 HIFLOAT4_SCALE storage.");
            xsType = cann_ops_transformer::ACL_HIFLOAT4_SCALE;
        } else {
            xsType = GetMxScaleAclDtype(xScaleDtype, xScale, "x_scale");
        }
        const int64_t m = x.size(kDim0);
        const int64_t n = ws.size(kDim2);
        const int64_t outColDivisor = hifX ? 4 : 2;
        TORCH_CHECK(n >= 0 && n % outColDivisor == 0, "The logical N dimension is invalid: ", n, ".");
        at::Tensor output;
        at::Tensor outputScale;
        {
            const c10::OptionalDeviceGuard deviceGuard(c10::Device(x.device()));
            output = at::empty({m, n / outColDivisor},
                               x.options().dtype(hifX ? at::ScalarType::Byte : at::ScalarType::Float8_e4m3fn));
            outputScale = at::empty({m, CeilDiv(n / kSwigluSplitFactor, kMxGroupSize), hifX ? 1 : kMxScalePairSize},
                                    x.options().dtype(hifX ? at::ScalarType::Int : at::ScalarType::Byte));
            if (!hifX) {
                outputScale = outputScale.view(at::ScalarType::Float8_e8m0fnu);
            }
        }
        auto attrs = MakeQuantAttrs(dequantMode, dequantDtype, quantMode, groupListType, swigluMode, clampLimit,
                                    gluAlpha, gluBias, scaleAlg, dstTypeMax);
        LaunchQuant(x, weight, weightScale, xScale, groupList, smoothScale, weightAssistMatrix, tuningConfig, roundMode,
                    xType, cann_ops_transformer::ACL_HIFLOAT4, cann_ops_transformer::ACL_HIFLOAT4_SCALE, xsType,
                    outType, false, output, outputScale, attrs);
        return {output, c10::optional<at::Tensor>(outputScale)};
    }
    const bool isA4W4 = IsFp4Input(x, xDtype);
    const aclDataType xAclDtype = isA4W4 ? GetFp4AclDtype(x, "x", xDtype) : GetTensorAclDtype(xDtype, x, "x");
    const bool isA8W4 = xAclDtype == ACL_FLOAT8_E4M3FN && IsFp4Input(weight[0], weightDtype);
    const aclDataType weightAclDtype = (isA8W4 || isA4W4) ? GetFp4AclDtype(weight[0], "weight", weightDtype) :
                                                            GetTensorAclDtype(weightDtype, weight[0], "weight");
    const aclDataType outputAclDtype = GetOutputDtype(quantDtype, isA4W4);
    const int64_t m = x.size(kDim0);
    const int64_t n = InferLogicalN(weightScale[0], x, isA8W4);
    const int64_t outColDivisor =
        (outputAclDtype == ACL_FLOAT4_E2M1 || outputAclDtype == ACL_FLOAT4_E1M2) ? 4 : kSwigluSplitFactor;
    TORCH_CHECK(n >= 0 && n % outColDivisor == 0, "The logical N dimension is invalid: ", n, ".");
    const aclDataType weightScaleAclDtype = GetMxScaleAclDtype(weightScaleDtype, weightScale[0], "weight_scale");
    const aclDataType xScaleAclDtype = GetMxScaleAclDtype(xScaleDtype, xScale, "x_scale");

    at::Tensor output, outputScale;
    std::tie(output, outputScale) = AllocateOutputs(x, m, n, outputAclDtype);

    auto attrs = MakeQuantAttrs(dequantMode, dequantDtype, quantMode, groupListType, swigluMode, clampLimit, gluAlpha,
                                gluBias, scaleAlg, dstTypeMax);
    LaunchQuant(x, weight, weightScale, xScale, groupList, smoothScale, weightAssistMatrix, tuningConfig, roundMode,
                xAclDtype, weightAclDtype, weightScaleAclDtype, xScaleAclDtype, outputAclDtype, isA8W4, output,
                outputScale, attrs);
    return {output, c10::optional<at::Tensor>(outputScale)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_matmul_swiglu_quant", &grouped_matmul_swiglu_quant,
          "GroupedMatmulSwigluQuant V3 MX WeightNz torch wrapper");
}
} // namespace op_api
