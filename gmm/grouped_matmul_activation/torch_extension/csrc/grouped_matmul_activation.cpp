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

#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "aclnn_common.h"

namespace op_api {
namespace {
constexpr int64_t kDim0 = 0L;
constexpr int64_t kDim2 = 2L;
constexpr int64_t kMatrixRank = 2L;
constexpr int64_t kWeightRank = 3L;
constexpr int64_t kWeightScaleRank = 4L;
constexpr int64_t kSwigluSplitFactor = 2L;
constexpr int64_t FEATURE_ALIGNMENT = 128L;
constexpr int64_t MAX_EXPERTS = 1024L;
constexpr int64_t MAX_DIM = std::numeric_limits<int32_t>::max();
constexpr int64_t DEQUANT_MODE = 2L;
constexpr int64_t kFloatDequantDtype = 0L;
constexpr char kSwigluActType[] = "swiglu";

// The common converter labels rank-three base tensors as NCL. GMMA needs a single ND weight,
// including transpose views whose original strides and storage offset must reach ACLNN.
struct GmmaNdWeight {
    const at::Tensor& weight;
};

aclTensorList* ConvertType(const GmmaNdWeight& arg)
{
    static const auto createTensor = GET_OP_API_FUNC(aclCreateTensor);
    static const auto createList = GET_OP_API_FUNC(aclCreateTensorList);
    static const auto destroyTensor = GET_OP_API_FUNC(aclDestroyTensor);
    if (createTensor == nullptr || createList == nullptr || destroyTensor == nullptr) {
        return nullptr;
    }

    const auto& weight = arg.weight;
    const auto dtype = ConvertToAclDataType(weight.scalar_type());
    const int64_t storageSize = static_cast<int64_t>(weight.storage().nbytes() / weight.itemsize());
    std::unique_ptr<aclTensor, _aclDestroyTensor> descriptor(
        createTensor(weight.sizes().data(), weight.dim(), dtype, weight.strides().data(),
                     ConvertToAclStorageOffset(weight, dtype), ACL_FORMAT_ND, &storageSize, 1,
                     const_cast<void*>(weight.storage().data())),
        destroyTensor);
    if (!descriptor) {
        return nullptr;
    }
    const aclTensor* items[] = {descriptor.get()};
    auto* list = createList(items, 1);
    if (list != nullptr) {
        // A successfully created list owns its element and is released by ACLNN_CMD.
        descriptor.release();
    }
    return list;
}

aclDataType ResolveInputDtype(const at::Tensor& tensor, const c10::optional<int64_t>& dtype, aclDataType expected,
                              const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined.");
    const aclDataType resolved = dtype.has_value() ? GetAclDataType(dtype.value()) : expected;
    TORCH_CHECK(resolved == expected, name, " specifies an unsupported logical dtype.");
    const bool isByteStorage =
        tensor.scalar_type() == at::ScalarType::Char || tensor.scalar_type() == at::ScalarType::Byte;
    TORCH_CHECK(isByteStorage || ConvertToAclDataType(tensor.scalar_type()) == expected, name,
                " must use byte storage or the matching native dtype.");
    return resolved;
}

void CheckSingleTensorList(const std::vector<at::Tensor>& tensors, const char* name)
{
    TORCH_CHECK(tensors.size() == 1UL && tensors[0].defined(), name, " must contain exactly one defined tensor.");
}
} // namespace

at::Tensor grouped_matmul_activation(
    const at::Tensor& x, const c10::optional<at::Tensor>& xScale, const at::Tensor& groupList,
    const std::vector<at::Tensor>& weight, const std::vector<at::Tensor>& weightScale,
    const c10::optional<std::vector<at::Tensor>>& bias, const std::string& activationType, int64_t groupListType,
    const c10::optional<std::vector<int64_t>>& tuningConfig, int64_t swigluMode, double clampLimit, double gluAlpha,
    double gluBias, const c10::optional<int64_t>& xDtype, const c10::optional<int64_t>& weightDtype,
    const c10::optional<int64_t>& xScaleDtype, const c10::optional<int64_t>& weightScaleDtype)
{
    CheckSingleTensorList(weight, "weight");
    TORCH_CHECK(groupList.scalar_type() == at::ScalarType::Long, "group_list must have torch.int64 dtype.");
    TORCH_CHECK(!bias.has_value() || bias->empty(), "bias must be None or an empty TensorList.");
    TORCH_CHECK(x.dim() == kMatrixRank && weight[0].dim() == kWeightRank, "x must be 2D and weight[0] must be 3D.");
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be an NPU tensor.");
    TORCH_CHECK(weight[0].device() == x.device(), "weight[0] must be on the same NPU device as x.");
    TORCH_CHECK(groupList.device().is_cpu() || groupList.device() == x.device(),
                "group_list must be on CPU or the same NPU device as x.");
    TORCH_CHECK(activationType == kSwigluActType, "only activation_type='swiglu' is supported.");

    const int64_t m = x.size(kDim0);
    const bool isNonQuant = x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf;
    if (isNonQuant) {
        TORCH_CHECK(weight[0].scalar_type() == x.scalar_type(), "ND x and weight must have the same dtype.");
        TORCH_CHECK(IsOpInputBaseFormat(weight[0]), "Non-quantized weight must use a base format.");
        const int64_t e = weight[0].size(0);
        const int64_t k = x.size(1);
        const int64_t n = weight[0].size(kDim2);
        TORCH_CHECK(groupList.dim() == 1 && e >= 1 && e <= MAX_EXPERTS && groupList.numel() == e,
                    "Non-quantized group_list must be 1D with one entry per expert (1 to 1024).");
        TORCH_CHECK(m > 0 && m <= MAX_DIM && k > 0 && k <= MAX_DIM && n > 0 && n <= MAX_DIM && weight[0].size(1) == k &&
                        k % FEATURE_ALIGNMENT == 0 && e <= std::numeric_limits<int64_t>::max() / k / n,
                    "Non-quantized requires valid M, K, N and addressable weight[E,K,N] with K divisible by 128.");
        TORCH_CHECK(!xScale.has_value() && weightScale.empty(), "Non-quantized requires absent scales.");
        TORCH_CHECK(!xDtype && !weightDtype && !xScaleDtype && !weightScaleDtype,
                    "Non-quantized inputs use their native dtype without overrides.");
    } else {
        TORCH_CHECK(xScale.has_value(), "A4W4 requires x_scale.");
        CheckSingleTensorList(weightScale, "weight_scale");
        TORCH_CHECK(weightScale[0].dim() == kWeightScaleRank, "weight_scale[0] must be 4D.");
        TORCH_CHECK(xScale->device() == x.device() && weightScale[0].device() == x.device(),
                    "x_scale and weight_scale[0] must be on the same NPU device as x.");
    }
    const int64_t logicalN = isNonQuant ? weight[0].size(kDim2) : weightScale[0].size(kDim2);
    TORCH_CHECK(logicalN > 0L && logicalN % FEATURE_ALIGNMENT == 0L,
                "logical N must be positive and divisible by 128.");
    at::Tensor groupListForOp = groupList;
    if (groupList.device().is_cpu()) {
        groupListForOp = groupList.contiguous().to(x.device());
    }
    at::Tensor y;
    {
        const c10::OptionalDeviceGuard deviceGuard(c10::Device(x.device()));
        const auto yType = isNonQuant ? x.scalar_type() : at::kBFloat16;
        y = at::empty({m, logicalN / kSwigluSplitFactor}, x.options().dtype(yType));
    }

    const std::vector<at::Tensor> emptyBias;
    const std::vector<at::Tensor>& biasValue = bias.has_value() ? bias.value() : emptyBias;
    at::TensorList biasRef = biasValue;
    c10::optional<at::IntArrayRef> tuningConfigRef = c10::nullopt;
    if (tuningConfig.has_value()) {
        tuningConfigRef = at::IntArrayRef(tuningConfig.value());
    }
    at::TensorList weightScaleRef = weightScale;
    if (isNonQuant) {
        GmmaNdWeight weightNd{weight[0]};
        static_assert(std::is_same_v<decltype(::ConvertTypes(weightNd)), std::tuple<aclTensorList*>>);
        ACLNN_CMD(aclnnGroupedMatmulActivation, x, xScale, groupListForOp, weightNd, weightScaleRef, biasRef,
                  DEQUANT_MODE, kFloatDequantDtype, activationType, groupListType, tuningConfigRef, swigluMode,
                  clampLimit, gluAlpha, gluBias, y);
        return y;
    }
    at::TensorList weightRef = weight;
    TensorWrapper xWrapper = {x, ResolveInputDtype(x, xDtype, ACL_FLOAT4_E2M1, "x")};
    TensorWrapper xScaleWrapper = {*xScale, ResolveInputDtype(*xScale, xScaleDtype, ACL_FLOAT8_E8M0, "x_scale")};
    TensorListWrapper weightWrapper = {weightRef, ResolveInputDtype(weight[0], weightDtype, ACL_FLOAT4_E2M1, "weight")};
    TensorListWrapper weightScaleWrapper = {
        weightScaleRef, ResolveInputDtype(weightScale[0], weightScaleDtype, ACL_FLOAT8_E8M0, "weight_scale")};
    TensorListWrapper biasWrapper = {biasRef, ACL_BF16};
    TensorWrapper yWrapper = {y, ACL_BF16};

    ACLNN_CMD(aclnnGroupedMatmulActivationWeightNz, xWrapper, xScaleWrapper, groupListForOp, weightWrapper,
              weightScaleWrapper, biasWrapper, DEQUANT_MODE, kFloatDequantDtype, activationType, groupListType,
              tuningConfigRef, swigluMode, clampLimit, gluAlpha, gluBias, yWrapper);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_matmul_activation", &grouped_matmul_activation, "GroupedMatmulActivation torch wrapper");
}
} // namespace op_api
