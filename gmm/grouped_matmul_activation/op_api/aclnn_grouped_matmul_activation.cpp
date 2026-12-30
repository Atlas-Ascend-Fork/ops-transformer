/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_matmul_activation.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "../../common/op_api/gmm_tensor_storage_check.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "log/log.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace l0op {
namespace {
OP_TYPE_REGISTER(GroupedMatmulActivation);

const aclTensor* GroupedMatmulActivationNoQuant(const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList,
                                                const aclTensorList* weight, const aclTensorList* weightScale,
                                                int64_t dequantMode, int64_t dequantDtype, const char* actType,
                                                int64_t groupListType, const aclIntArray* tuningConfig,
                                                int64_t swigluMode, float clampLimit, float gluAlpha, float gluBias,
                                                bool transposeWeight, aclOpExecutor* executor)
{
    auto* emptyBiasTensor = executor->AllocTensor(Shape({0}), DataType::DT_BF16, ge::FORMAT_ND);
    CHECK_RET(emptyBiasTensor != nullptr, nullptr);
    const auto* emptyBias = executor->AllocTensorList(&emptyBiasTensor, 1);
    CHECK_RET(emptyBias != nullptr, nullptr);
    L0_DFX(GroupedMatmulActivationNoQuant, x, xScale, groupList, weight, weightScale, emptyBias, dequantMode,
           dequantDtype, actType, groupListType, tuningConfig, swigluMode, clampLimit, gluAlpha, gluBias,
           transposeWeight);

    const int64_t n = (*weight)[0]->GetViewShape().GetDim(transposeWeight ? 1 : 2);
    auto* out = executor->AllocTensor(Shape({x->GetViewShape().GetDim(0), n / 2}), x->GetDataType(), ge::FORMAT_ND);
    CHECK_RET(out != nullptr, nullptr);
    auto status = INFER_SHAPE(GroupedMatmulActivation, OP_INPUT(x, xScale, groupList, weight, weightScale, emptyBias),
                              OP_OUTPUT(out),
                              OP_ATTR(dequantMode, dequantDtype, actType, groupListType, tuningConfig, swigluMode,
                                      clampLimit, gluAlpha, gluBias, transposeWeight));
    if (status != ACLNN_SUCCESS) {
        OP_LOGE(status, "GroupedMatmulActivation shape inference failed, status %d", static_cast<int>(status));
        return nullptr;
    }
    status = ADD_TO_LAUNCHER_LIST_AICORE(GroupedMatmulActivation,
                                         OP_INPUT(x, xScale, groupList, weight, weightScale, emptyBias), OP_OUTPUT(out),
                                         OP_ATTR(dequantMode, dequantDtype, actType, groupListType, tuningConfig,
                                                 swigluMode, clampLimit, gluAlpha, gluBias, transposeWeight));
    if (status != ACLNN_SUCCESS) {
        OP_LOGE(status, "GroupedMatmulActivation launcher registration failed, status %d", static_cast<int>(status));
        return nullptr;
    }
    return out;
}
} // namespace
} // namespace l0op

namespace {
constexpr char API_NAME[] = "aclnnGroupedMatmulActivationGetWorkspaceSize";
constexpr int64_t COMPAT_DEQUANT_MODE = 2;
constexpr int64_t FLOAT_DEQUANT_DTYPE = 0;
constexpr int64_t SPLIT_SWIGLU_MODE = 2;
constexpr int64_t FEATURE_ALIGNMENT = 128;
constexpr int64_t MAX_EXPERTS = 1024;

bool IsNd(const aclTensor* tensor)
{
    return ge::GetPrimaryFormat(tensor->GetStorageFormat()) == Format::FORMAT_ND;
}

bool IsEmptyList(const aclTensorList* list)
{
    return list == nullptr || list->Size() == 0;
}

bool FitsFloat(double value)
{
    return std::isfinite(value) && std::fabs(value) <= static_cast<double>(std::numeric_limits<float>::max());
}

const aclTensor* PrepareContiguousNd(const aclTensor* tensor, aclOpExecutor* executor)
{
    const auto* contiguous = l0op::Contiguous(tensor, executor);
    CHECK_RET(contiguous != nullptr, nullptr);
    if (IsNd(contiguous)) {
        return contiguous;
    }
    auto* view = executor->CreateView(contiguous, contiguous->GetViewShape(), contiguous->GetViewOffset());
    CHECK_RET(view != nullptr, nullptr);
    view->SetViewFormat(Format::FORMAT_ND);
    view->SetOriginalFormat(Format::FORMAT_ND);
    view->SetStorageFormat(Format::FORMAT_ND);
    view->SetStorageShape(contiguous->GetStorageShape());
    return view;
}

aclnnStatus CheckInputs(const aclTensor* x, const aclTensor* groupList, const aclTensorList* weight, const aclTensor* y,
                        bool& transposeWeight)
{
    if (x == nullptr || groupList == nullptr || weight == nullptr || y == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "%s requires x, groupList, weight and y", API_NAME);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (weight->Size() != 1 || (*weight)[0] == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires a TensorList containing one weight tensor", API_NAME);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto* weightTensor = (*weight)[0];
    const auto dtype = x->GetDataType();
    if ((dtype != DataType::DT_BF16 && dtype != DataType::DT_FLOAT16) || weightTensor->GetDataType() != dtype ||
        y->GetDataType() != dtype || groupList->GetDataType() != DataType::DT_INT64 || !IsNd(x) ||
        !IsNd(weightTensor) || !IsNd(groupList) || !IsNd(y) ||
        gert::TensorPlacementUtils::IsOnHost(groupList->GetPlacement())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s requires matching FP16/BF16 ND x, weight and y "
                "and Device INT64 ND groupList",
                API_NAME);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& xShape = x->GetViewShape();
    const auto& wShape = weightTensor->GetViewShape();
    const auto& gShape = groupList->GetViewShape();
    const auto& yShape = y->GetViewShape();
    if (xShape.GetDimNum() != 2 || wShape.GetDimNum() != 3 || gShape.GetDimNum() != 1 || yShape.GetDimNum() != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires x[M,K], weight[E,K,N], groupList[E] and y[M,N/2]", API_NAME);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t m = xShape.GetDim(0);
    const int64_t k = xShape.GetDim(1);
    const int64_t e = wShape.GetDim(0);
    const int64_t n = wShape.GetDim(2);
    // Validate the logical dimensions before storage arithmetic. N is the full weight width, not y's width.
    constexpr int64_t maxDim = std::numeric_limits<int32_t>::max();
    if (m <= 0 || m > maxDim || n <= 0 || n > maxDim || k <= 0 || k > maxDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires M, N and K in [1, %ld], got M=%ld, N=%ld, K=%ld", API_NAME,
                maxDim, m, n, k);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (e < 1 || e > MAX_EXPERTS || gShape.GetDim(0) != e || e > std::numeric_limits<int64_t>::max() / k / n ||
        k % FEATURE_ALIGNMENT != 0 || n % FEATURE_ALIGNMENT != 0 || wShape.GetDim(1) != k || yShape.GetDim(0) != m ||
        yShape.GetDim(1) != n / 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s has invalid M, K, N, E or output shape", API_NAME);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!gmm::CheckTensorStorageBounds(x, API_NAME, "x") ||
        !gmm::CheckTensorStorageBounds(weightTensor, API_NAME, "weight") ||
        !gmm::CheckTensorStorageBounds(groupList, API_NAME, "groupList") ||
        !gmm::CheckTensorStorageBounds(y, API_NAME, "y")) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& strides = weightTensor->GetViewStrides();
    transposeWeight = strides[0] == k * n && strides[1] == 1 && strides[2] == k;
    return ACLNN_SUCCESS;
}

const aclTensorList* PrepareWeight(const aclTensor* weight, bool transposeWeight, aclOpExecutor* executor)
{
    if (transposeWeight) {
        const auto& shape = weight->GetViewShape();
        const Shape normalizedShape({shape.GetDim(0), shape.GetDim(2), shape.GetDim(1)});
        auto* view = executor->CreateView(weight, normalizedShape, weight->GetViewOffset());
        CHECK_RET(view != nullptr, nullptr);
        view->SetStorageFormat(Format::FORMAT_ND);
        weight = view;
    }
    const aclTensor* contiguousWeight = PrepareContiguousNd(weight, executor);
    CHECK_RET(contiguousWeight != nullptr, nullptr);
    return executor->AllocTensorList(&contiguousWeight, 1);
}
} // namespace

extern "C" {
aclnnStatus aclnnGroupedMatmulActivationGetWorkspaceSize(
    const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList, const aclTensorList* weight,
    const aclTensorList* weightScale, const aclTensorList* bias, int64_t dequantMode, int64_t dequantDtype,
    const char* actType, int64_t groupListType, const aclIntArray* tuningConfig, int64_t swigluMode, double clampLimit,
    double gluAlpha, double gluBias, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "%s requires workspaceSize and executor", API_NAME);
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    bool transposeWeight = false;
    const auto status = CheckInputs(x, groupList, weight, y, transposeWeight);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    if (xScale != nullptr || !IsEmptyList(weightScale) || !IsEmptyList(bias) ||
        (tuningConfig != nullptr && tuningConfig->Size() != 0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires empty xScale, weightScale, bias and tuningConfig", API_NAME);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dequantMode != COMPAT_DEQUANT_MODE || dequantDtype != FLOAT_DEQUANT_DTYPE || actType == nullptr ||
        std::strcmp(actType, "swiglu") != 0 || swigluMode != SPLIT_SWIGLU_MODE ||
        (groupListType != 0 && groupListType != 1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s requires dequantMode=%ld, dequantDtype=%ld (FLOAT), actType=swiglu, swigluMode=%ld (split), "
                "groupListType=0 or 1. Got dequantMode=%ld, dequantDtype=%ld, actType=%s, swigluMode=%ld, "
                "groupListType=%ld.",
                API_NAME, COMPAT_DEQUANT_MODE, FLOAT_DEQUANT_DTYPE, SPLIT_SWIGLU_MODE, dequantMode, dequantDtype,
                actType == nullptr ? "null" : actType, swigluMode, groupListType);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!FitsFloat(clampLimit) || static_cast<float>(clampLimit) <= 0.0F || !FitsFloat(gluAlpha) ||
        !FitsFloat(gluBias)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s requires finite FLOAT values and positive clampLimit, got clampLimit=%g, gluAlpha=%g, gluBias=%g.",
                API_NAME, clampLimit, gluAlpha, gluBias);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto arch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch != NpuArch::DAV_3510 && arch != NpuArch::DAV_9201 && arch != NpuArch::DAV_9202) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s requires Ascend 950, Ascend 960DT or Ascend 960PR, got architecture %u.",
                API_NAME, static_cast<unsigned>(arch));
        return ACLNN_ERR_PARAM_INVALID;
    }

    L2_DFX_PHASE_1(aclnnGroupedMatmulActivation,
                   DFX_IN(x, xScale, groupList, weight, weightScale, bias, dequantMode, dequantDtype, actType,
                          groupListType, tuningConfig, swigluMode, clampLimit, gluAlpha, gluBias),
                   DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    const auto* xForOp = PrepareContiguousNd(x, uniqueExecutor.get());
    const auto* groupsForOp = PrepareContiguousNd(groupList, uniqueExecutor.get());
    const auto* weightForOp = PrepareWeight((*weight)[0], transposeWeight, uniqueExecutor.get());
    CHECK_RET(xForOp != nullptr && groupsForOp != nullptr && weightForOp != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // The registered ABI retains typed scale slots for both non-quantized input combinations.
    auto* emptyScale = uniqueExecutor->AllocTensor(Shape({0}), DataType::DT_FLOAT8_E8M0, ge::FORMAT_ND);
    CHECK_RET(emptyScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const auto* emptyWeightScale = uniqueExecutor->AllocTensorList(&emptyScale, 1);
    CHECK_RET(emptyWeightScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const auto* result = l0op::GroupedMatmulActivationNoQuant(
        xForOp, emptyScale, groupsForOp, weightForOp, emptyWeightScale, dequantMode, dequantDtype, actType,
        groupListType, tuningConfig, swigluMode, static_cast<float>(clampLimit), static_cast<float>(gluAlpha),
        static_cast<float>(gluBias), transposeWeight, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, y, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulActivation(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    if (executor == nullptr || (workspaceSize != 0 && workspace == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "aclnnGroupedMatmulActivation requires executor and workspace when needed");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_2(aclnnGroupedMatmulActivation);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
} // extern "C"
