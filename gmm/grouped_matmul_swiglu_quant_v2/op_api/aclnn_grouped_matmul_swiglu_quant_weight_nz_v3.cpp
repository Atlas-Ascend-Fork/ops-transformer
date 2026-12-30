/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_matmul_swiglu_quant_weight_nz_v3.h"
#include "grouped_matmul_activation.h"
#include "grouped_matmul_activation_prepare.h"
#include "common/include/op_host/op_const_def_transformer.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>
#include "../../common/op_api/gmm_tensor_storage_check.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "grouped_matmul_swiglu_quant_v2.h"
#include "grouped_matmul_swiglu_quant_api_check_utils.h"
#include "mc2_log_compat.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "util/math_util.h"

using namespace op;

namespace {
constexpr int64_t DIMENSION_STEP = 1;
constexpr int64_t CONTIGUOUS_ELEMENT_STRIDE = 1;
constexpr size_t X_K_DIM = 1;
constexpr size_t BATCHED_MATRIX_ROW_DIM = 1;
constexpr size_t BATCHED_MATRIX_COLUMN_DIM = 2;
constexpr size_t SCALE_PAIR_DIM = 3;
constexpr size_t EMPTY_TENSOR_RANK = 1;
constexpr size_t MATRIX_2D_RANK = 2;
constexpr size_t MATRIX_3D_RANK = 3;
constexpr size_t SCALE_3D_RANK = 3;
constexpr size_t SCALE_4D_RANK = 4;
constexpr size_t NZ_STORAGE_EXTRA_DIMS = 2;
constexpr size_t NZ_STORAGE_4D_RANK = 4;
constexpr size_t NZ_STORAGE_5D_RANK = 5;
constexpr size_t NZ_N1_OFFSET_FROM_END = 4;
constexpr size_t NZ_K1_OFFSET_FROM_END = 3;
constexpr size_t ROW_DIM_OFFSET_FROM_END = 2;
constexpr size_t SCALE_ROW_OFFSET_FROM_END = 3;
constexpr int64_t MIN_GROUP_NUM = 1;
constexpr int64_t NZ_FP8_C0 = 32;
constexpr int64_t NZ_FP4_C0 = 64;
constexpr int64_t NZ_K0 = 16;
constexpr int64_t MX_SCALE_GROUP_SIZE = 64;
constexpr int64_t MX_SCALE_PAIR_SIZE = 2;
constexpr int64_t HIF4_SCALE_PAIR_SIZE = 1;
constexpr int64_t FP4_MIN_K_EXCLUSIVE = 2;
constexpr int64_t EVEN_DIVISOR = 2;
constexpr int64_t HIF4_MIXED_K_ALIGN = 32;
constexpr int64_t HIF4_N_ALIGN = 128;
constexpr int64_t NO_CLAMP_SWIGLU_MODE = 0;
constexpr int64_t SPLIT_SWIGLU_MODE = 2;
constexpr int64_t HIF4_QUANT_MODE = 3;
constexpr int64_t GROUP_LIST_COUNTS = 1;
constexpr size_t OUTPUT_SCALE_RESULT_INDEX = 1;

constexpr char API_NAME[] = "aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize";
constexpr char EXECUTE_API_NAME[] = "aclnnGroupedMatmulSwigluQuantWeightNzV3";

#define GMM_SWIGLU_V3_CHECK_WITH_LOG(cond, retCode, logExpr) \
    do { \
        if (!(cond)) { \
            logExpr; \
            return retCode; \
        } \
    } while (0)

bool IsMxfp8(DataType dtype)
{
    return dtype == DataType::DT_FLOAT8_E4M3FN;
}

bool IsMxfp4A4W4(DataType xDtype, DataType weightDtype)
{
    return (xDtype == DataType::DT_FLOAT4_E2M1 || xDtype == DataType::DT_FLOAT4_E1M2) &&
           (weightDtype == DataType::DT_FLOAT4_E2M1 || weightDtype == DataType::DT_FLOAT4_E1M2);
}

bool IsMxA8W4(DataType xDtype, DataType weightDtype)
{
    return IsMxfp8(xDtype) && weightDtype == DataType::DT_FLOAT4_E2M1;
}

bool IsNzFormat(const aclTensor* tensor)
{
    return tensor != nullptr && ge::GetPrimaryFormat(tensor->GetStorageFormat()) == op::Format::FORMAT_FRACTAL_NZ;
}

bool IsTransposedWeight(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto& shape = tensor->GetViewShape();
    const size_t rank = shape.GetDimNum();
    if (rank != MATRIX_2D_RANK && rank != MATRIX_3D_RANK) {
        return false;
    }
    const auto strides = tensor->GetViewStrides();
    const bool transposedStride =
        strides[rank - ROW_DIM_OFFSET_FROM_END] == 1 &&
        strides[rank - 1] == shape.GetDim(rank - ROW_DIM_OFFSET_FROM_END) &&
        (rank == MATRIX_2D_RANK || tensor->IsEmpty() ||
         strides[0] == shape.GetDim(BATCHED_MATRIX_ROW_DIM) * shape.GetDim(BATCHED_MATRIX_COLUMN_DIM));
    if (transposedStride) {
        return true;
    }
    if (tensor->IsEmpty()) {
        const auto& storage = tensor->GetStorageShape();
        const size_t storageRank = storage.GetDimNum();
        if (storageRank == rank + NZ_STORAGE_EXTRA_DIMS && IsNzFormat(tensor)) {
            const int64_t c0 = storage.GetDim(storageRank - 1);
            if (c0 == NZ_FP8_C0 || c0 == NZ_FP4_C0) {
                const int64_t k = shape.GetDim(rank - ROW_DIM_OFFSET_FROM_END);
                const int64_t n = shape.GetDim(rank - 1);
                const bool nonTransposed =
                    storage.GetDim(storageRank - NZ_N1_OFFSET_FROM_END) == Ops::Base::CeilDiv(n, c0) &&
                    storage.GetDim(storageRank - NZ_K1_OFFSET_FROM_END) == Ops::Base::CeilDiv(k, NZ_K0);
                const bool transposed =
                    storage.GetDim(storageRank - NZ_N1_OFFSET_FROM_END) == Ops::Base::CeilDiv(k, c0) &&
                    storage.GetDim(storageRank - NZ_K1_OFFSET_FROM_END) == Ops::Base::CeilDiv(n, NZ_K0);
                if (nonTransposed != transposed) {
                    return transposed;
                }
            }
        }
    }
    return false;
}

bool IsTransposedWeightScale(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto& shape = tensor->GetViewShape();
    const size_t rank = shape.GetDimNum();
    if (rank != SCALE_3D_RANK && rank != SCALE_4D_RANK) {
        return false;
    }
    const auto strides = tensor->GetViewStrides();
    const int64_t factor =
        tensor->GetDataType() == Ops::Transformer::DT_HIFLOAT4_SCALE ? HIF4_SCALE_PAIR_SIZE : MX_SCALE_PAIR_SIZE;
    if (strides[rank - 1] == 1 && strides[rank - SCALE_ROW_OFFSET_FROM_END] == factor &&
        strides[rank - ROW_DIM_OFFSET_FROM_END] == shape.GetDim(rank - SCALE_ROW_OFFSET_FROM_END) * factor &&
        (factor == MX_SCALE_PAIR_SIZE || rank == SCALE_3D_RANK || tensor->IsEmpty() ||
         strides[0] == shape.GetDim(BATCHED_MATRIX_ROW_DIM) * shape.GetDim(BATCHED_MATRIX_COLUMN_DIM))) {
        return true;
    }
    return false;
}

aclnnStatus CheckShapeAndTranspose(const char* opName, const aclTensor* x, const aclTensorList* weight,
                                   const aclTensorList* weightScale, bool& transposeWeight)
{
    transposeWeight = IsTransposedWeight((*weight)[0]);
    for (size_t i = 0; i < weight->Size(); ++i) {
        const auto& weightShape = (*weight)[i]->GetViewShape();
        const size_t nAxis = weightShape.GetDimNum() == 2 ? BATCHED_MATRIX_ROW_DIM : BATCHED_MATRIX_COLUMN_DIM;
        CHECK_RET(gmm::CheckMKNRange(opName, x->GetViewShape().GetDim(0), x->GetViewShape().GetDim(X_K_DIM),
                                     weightShape.GetDim(nAxis)),
                  ACLNN_ERR_PARAM_INVALID);
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            IsTransposedWeight((*weight)[i]) == transposeWeight &&
                ((*weightScale)[i]->IsEmpty() || IsTransposedWeightScale((*weightScale)[i]) == transposeWeight),
            ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                opName, "weightScale", "all weight and weightScale tensors must have the same transpose setting"));
    }
    return ACLNN_SUCCESS;
}

aclnnStatus NormalizeTransposedTensorList(const aclTensorList* input, const aclTensorList*& output, bool isWeightScale,
                                          aclOpExecutor* executor)
{
    std::vector<aclTensor*> tensors;
    tensors.reserve(input->Size());
    for (size_t index = 0; index < input->Size(); ++index) {
        const aclTensor* tensor = (*input)[index];
        const auto& viewShape = tensor->GetViewShape();
        const size_t rank = viewShape.GetDimNum();
        const size_t firstAxis = rank - (isWeightScale ? SCALE_ROW_OFFSET_FROM_END : ROW_DIM_OFFSET_FROM_END);
        op::Shape shape;
        shape.SetScalar();
        for (size_t axis = 0; axis < rank; ++axis) {
            const size_t sourceAxis = axis == firstAxis ? firstAxis + 1 : (axis == firstAxis + 1 ? firstAxis : axis);
            shape.AppendDim(viewShape.GetDim(sourceAxis));
        }
        aclTensor* normalized = executor->CreateView(tensor, shape, tensor->GetViewOffset());
        CHECK_RET(normalized != nullptr, ACLNN_ERR_INNER_NULLPTR);
        normalized->SetViewFormat(tensor->GetViewFormat());
        normalized->SetOriginalFormat(tensor->GetOriginalFormat());
        normalized->SetStorageFormat(tensor->GetStorageFormat());
        normalized->SetStorageShape(tensor->GetStorageShape());
        tensors.emplace_back(normalized);
    }
    output = executor->AllocTensorList(tensors.data(), tensors.size());
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus NormalizeMXTranspose(const aclTensorList* weight, const aclTensorList* weightScale, bool transposeWeight,
                                 const aclTensorList*& normalizedWeight, const aclTensorList*& normalizedWeightScale,
                                 aclOpExecutor* executor)
{
    normalizedWeight = weight;
    normalizedWeightScale = weightScale;
    if (!transposeWeight) {
        return ACLNN_SUCCESS;
    }
    CHECK_RET(NormalizeTransposedTensorList(weight, normalizedWeight, false, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(NormalizeTransposedTensorList(weightScale, normalizedWeightScale, true, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

bool IsEmptyTensorList(const aclTensorList* tensorList)
{
    if (tensorList == nullptr || tensorList->Size() == 0) {
        return true;
    }
    if (tensorList->Size() != gmm_swiglu_quant_v3::SINGLE_TENSOR_SIZE) {
        return false;
    }
    const aclTensor* tensor = (*tensorList)[gmm_swiglu_quant_v3::FIRST_TENSOR_INDEX];
    if (tensor == nullptr) {
        return true;
    }
    const auto& shape = tensor->GetViewShape();
    return shape.GetDimNum() == EMPTY_TENSOR_RANK && shape.GetDim(0) == 0;
}

aclnnStatus CheckOptionalInputs(const aclTensorList* weightAssistMatrix, const aclTensor* bias,
                                const aclIntArray* tuningConfigOptional)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        IsEmptyTensorList(weightAssistMatrix), ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weightAssistMatrix",
                                                 "weightAssistMatrix must be nullptr or an empty tensorList"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(bias == nullptr, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "bias", "bias must be nullptr"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        tuningConfigOptional == nullptr || tuningConfigOptional->Size() == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "tuningConfigOptional",
                                                 "tuningConfigOptional must be nullptr or an empty array"));
    return ACLNN_SUCCESS;
}

bool IsRepresentableFloat(double value)
{
    return std::isfinite(value) && std::fabs(value) <= static_cast<double>(std::numeric_limits<float>::max());
}

aclnnStatus CheckSwigluAttrs(int64_t swigluMode, double clampLimit, double gluAlpha, double gluBias,
                             const char* roundMode, int64_t scaleAlg, double dstTypeMax, bool allowNoClamp)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        swigluMode == SPLIT_SWIGLU_MODE || (allowNoClamp && swigluMode == NO_CLAMP_SWIGLU_MODE),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            API_NAME, "swigluMode", std::to_string(swigluMode),
            allowNoClamp ? "swigluMode must be 0 or 2 for the activation path" : "swigluMode must be 2"));
    if (swigluMode == SPLIT_SWIGLU_MODE) {
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            IsRepresentableFloat(clampLimit), ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "clampLimit", std::to_string(clampLimit),
                                                  "clampLimit must be finite and representable by float32"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            static_cast<float>(clampLimit) > 0.0F, ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                API_NAME, "clampLimit", std::to_string(clampLimit),
                "clampLimit must remain greater than 0 after conversion to float32 for swigluMode 2"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            IsRepresentableFloat(gluAlpha), ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "gluAlpha", std::to_string(gluAlpha),
                                                  "gluAlpha must be finite and representable by float32"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            IsRepresentableFloat(gluBias), ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "gluBias", std::to_string(gluBias),
                                                  "gluBias must be finite and representable by float32"));
    }
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        roundMode == nullptr || roundMode[0] == '\0' ||
            std::strcmp(roundMode, gmm_swiglu_quant_v3::DEFAULT_ROUND_MODE) == 0,
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "roundMode", roundMode == nullptr ? "nullptr" : roundMode,
                                              "roundMode must be nullptr, an empty string, or rint for MXFP8"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        scaleAlg == gmm_swiglu_quant_v3::SCALE_ALG_OCP || scaleAlg == gmm_swiglu_quant_v3::SCALE_ALG_CUBLAS,
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            API_NAME, "scaleAlg", std::to_string(scaleAlg),
            "scaleAlg must be 0 or 1 for MXFP8; scaleAlg 2 is only supported for FLOAT4_E2M1"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        std::isfinite(dstTypeMax) && dstTypeMax == gmm_swiglu_quant_v3::DEFAULT_DST_TYPE_MAX, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "dstTypeMax", std::to_string(dstTypeMax),
                                              "dstTypeMax must be 0.0 for MXFP8"));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckGmmAttrs(int64_t dequantMode, int64_t dequantDtype, int64_t quantMode, int64_t groupListType)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        dequantMode == gmm_swiglu_quant_v3::QUANT_MODE_MX, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "dequantMode", std::to_string(dequantMode),
                                              "dequantMode must be 2 (MX quantization)"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        dequantDtype == gmm_swiglu_quant_v3::DEQUANT_DTYPE_FLOAT, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "dequantDtype", std::to_string(dequantDtype),
                                              "dequantDtype must be 0 (ACL_FLOAT)"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(quantMode == gmm_swiglu_quant_v3::QUANT_MODE_MX, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "quantMode", std::to_string(quantMode),
                                                                       "quantMode must be 2 (MX quantization)"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        groupListType == 0 || groupListType == GROUP_LIST_COUNTS, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "groupListType", std::to_string(groupListType),
                                              "groupListType must be 0 or 1"));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckTensorDimNum(const aclTensor* tensor, const char* name, size_t expectedDimNum)
{
    const size_t actualDimNum = tensor->GetViewShape().GetDimNum();
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        actualDimNum == expectedDimNum, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            API_NAME, name, std::to_string(actualDimNum),
            (std::string("the dim num of ") + name + " must be " + std::to_string(expectedDimNum)).c_str()));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDimensionNumbers(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                                  const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                                  const aclTensor* outputScale)
{
    CHECK_RET(CheckTensorDimNum(x, "x", MATRIX_2D_RANK) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorDimNum(groupList, "groupList", EMPTY_TENSOR_RANK) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorDimNum(xScale, "xScale", SCALE_3D_RANK) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorDimNum(output, "output", MATRIX_2D_RANK) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    if (outputScale != nullptr) {
        CHECK_RET(CheckTensorDimNum(outputScale, "outputScale", SCALE_3D_RANK) == ACLNN_SUCCESS,
                  ACLNN_ERR_PARAM_INVALID);
    }
    const bool multi = (*weight)[0]->GetViewShape().GetDimNum() == MATRIX_2D_RANK;
    const size_t expectedCount = multi ? static_cast<size_t>(groupList->GetViewShape().GetDim(0)) : 1;
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weight->Size() == expectedCount && weightScale->Size() == expectedCount, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            API_NAME, "weight", "weight and weightScale must contain one batched tensor or E per-expert tensors"));
    for (size_t i = 0; i < expectedCount; ++i) {
        CHECK_RET(CheckTensorDimNum((*weight)[i], "weight", multi ? MATRIX_2D_RANK : MATRIX_3D_RANK) == ACLNN_SUCCESS,
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(
            CheckTensorDimNum((*weightScale)[i], "weightScale", multi ? SCALE_3D_RANK : SCALE_4D_RANK) == ACLNN_SUCCESS,
            ACLNN_ERR_PARAM_INVALID);
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            (*weight)[i]->GetStorageShape().GetDimNum() == (multi ? NZ_STORAGE_4D_RANK : NZ_STORAGE_5D_RANK),
            ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                API_NAME, "weight storageShape",
                "FRACTAL_NZ storage rank must be 4 for per-expert tensors and 5 for batched tensors"));
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtype(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                       const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                       const aclTensor* outputScale, bool activation = false)
{
    const aclTensor* weightTensor = (*weight)[gmm_swiglu_quant_v3::FIRST_TENSOR_INDEX];
    const aclTensor* weightScaleTensor = (*weightScale)[gmm_swiglu_quant_v3::FIRST_TENSOR_INDEX];
    const bool isMxfp8 = IsMxfp8(x->GetDataType()) && IsMxfp8(weightTensor->GetDataType());
    const bool isMxfp4A4W4 = IsMxfp4A4W4(x->GetDataType(), weightTensor->GetDataType());
    const bool isMxA8W4 = IsMxA8W4(x->GetDataType(), weightTensor->GetDataType());
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        isMxfp8 || isMxfp4A4W4 || isMxA8W4, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(API_NAME, "x, weight",
                                               std::string(op::ToString(x->GetDataType()).GetString()) + ", " +
                                                   op::ToString(weightTensor->GetDataType()).GetString(),
                                               "Expected E4M3FN/E4M3FN, E4M3FN/E2M1, or FP4/FP4 (E2M1 or E1M2)"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        xScale->GetDataType() == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "xScale", op::ToString(xScale->GetDataType()).GetString(),
                                              "xScale must be FLOAT8_E8M0"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weightScaleTensor->GetDataType() == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "weightScale",
                                              op::ToString(weightScaleTensor->GetDataType()).GetString(),
                                              "weightScale must be FLOAT8_E8M0"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        groupList->GetDataType() == DataType::DT_INT64, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "groupList", op::ToString(groupList->GetDataType()).GetString(),
                                              "groupList must be INT64"));
    const auto outType = output->GetDataType();
    const bool quantized =
        outType == DataType::DT_FLOAT8_E4M3FN ||
        (isMxfp4A4W4 && (outType == DataType::DT_FLOAT4_E2M1 || outType == DataType::DT_FLOAT4_E1M2));
    const bool bf16 = activation && isMxfp4A4W4 && outType == DataType::DT_BF16;
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        (bf16 && outputScale == nullptr) ||
            (quantized && outputScale != nullptr && outputScale->GetDataType() == DataType::DT_FLOAT8_E8M0),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            API_NAME, "output, outputScale",
            std::string(op::ToString(outType).GetString()) + ", " +
                (outputScale == nullptr ? "missing" : op::ToString(outputScale->GetDataType()).GetString()),
            "MXFP8 requires FLOAT8_E4M3FN output; MXFP4 supports FLOAT4_E2M1, FLOAT4_E1M2 or FLOAT8_E4M3FN output "
            "with FLOAT8_E8M0 outputScale, or BF16 with activation and no outputScale"));
    for (size_t i = 0; i < weight->Size(); ++i) {
        GMM_SWIGLU_V3_CHECK_WITH_LOG((*weight)[i]->GetDataType() == weightTensor->GetDataType(),
                                     ACLNN_ERR_PARAM_INVALID,
                                     OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                         API_NAME, "weight", "all weight tensors must have the same dtype"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG((*weightScale)[i]->GetDataType() == DataType::DT_FLOAT8_E8M0,
                                     ACLNN_ERR_PARAM_INVALID,
                                     OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                         API_NAME, "weightScale", "all weightScale tensors must have E8M0 dtype"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            IsNzFormat((*weight)[i]), ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weight", "all weight tensors must use FRACTAL_NZ"));
        GMM_SWIGLU_V3_CHECK_WITH_LOG(!op::IsPrivateFormat((*weightScale)[i]->GetStorageFormat()),
                                     ACLNN_ERR_PARAM_INVALID,
                                     OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                         API_NAME, "weightScale", "all weightScale tensors must use ND format"));
    }
    return ACLNN_SUCCESS;
}

bool IsDenseNdCompatibleFormat(op::Format format)
{
    // The Torch converter labels dense 3D/4D scale tensors NCL/NCHW.
    return format == op::Format::FORMAT_ND || format == op::Format::FORMAT_NCL || format == op::Format::FORMAT_NCHW;
}

aclnnStatus CheckFormat(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                        const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                        const aclTensor* outputScale)
{
    const bool isMxA8W4 = IsMxA8W4(x->GetDataType(), (*weight)[0]->GetDataType());
    const struct {
        const aclTensor* tensor;
        const char* name;
    } ndTensors[] = {{x, "x"},           {(*weightScale)[gmm_swiglu_quant_v3::FIRST_TENSOR_INDEX], "weightScale"},
                     {xScale, "xScale"}, {groupList, "groupList"},
                     {output, "output"}, {outputScale, "outputScale"}};
    for (const auto& item : ndTensors) {
        if (item.tensor == nullptr) {
            continue;
        }
        GMM_SWIGLU_V3_CHECK_WITH_LOG(isMxA8W4 ? IsDenseNdCompatibleFormat(item.tensor->GetStorageFormat()) :
                                                !op::IsPrivateFormat(item.tensor->GetStorageFormat()),
                                     ACLNN_ERR_PARAM_INVALID,
                                     OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                                         API_NAME, item.name, op::ToString(item.tensor->GetStorageFormat()).GetString(),
                                         isMxA8W4 ? "the format must be ND, NCL or NCHW" :
                                                    (std::string(item.name) + " must use ND format").c_str()));
    }
    const aclTensor* weightTensor = (*weight)[gmm_swiglu_quant_v3::FIRST_TENSOR_INDEX];
    GMM_SWIGLU_V3_CHECK_WITH_LOG(IsNzFormat(weightTensor), ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                                     API_NAME, "weight", op::ToString(weightTensor->GetStorageFormat()).GetString(),
                                     "weight must use FRACTAL_NZ format"));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckLogicalDimensions(int64_t m, int64_t k, int64_t e, int64_t weightE, int64_t n, bool isFp4Weight,
                                   bool activation = false)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(e >= MIN_GROUP_NUM && e <= gmm_swiglu_quant_v3::MAX_GROUP_NUM, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "groupList dim 0", std::to_string(e),
                                                                       "groupList dim 0 must be in range [1, 1024]"));
    const bool emptyOutput = m == 0 || n == 0;
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        m >= 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "M", std::to_string(m), "M must be non-negative"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(k >= 0 && (k != 0 || emptyOutput), ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "K", std::to_string(k),
                                                                       "K must be positive unless M or N is zero"));
    const int64_t nAlignment = isFp4Weight ? gmm_swiglu_quant_v3::MXFP4_N_ALIGN : gmm_swiglu_quant_v3::MXFP8_N_ALIGN;
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        n >= 0 && n % nAlignment == 0 && n % gmm_swiglu_quant_v3::SWIGLU_SPLIT_FACTOR == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "N", std::to_string(n),
                                              isFp4Weight ? "N must be non-negative and divisible by 128" :
                                                            "N must be non-negative and divisible by 64"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isFp4Weight || !activation || k % gmm_swiglu_quant_v3::MXFP4_K_ALIGN == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "K", std::to_string(k),
                                              "K must be divisible by 128 for MXFP4 BF16 output"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isFp4Weight || (emptyOutput && k == 0) || (k > FP4_MIN_K_EXCLUSIVE && k % EVEN_DIVISOR == 0),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "K", std::to_string(k),
                                              "K must be an even number greater than 2 for MXFP4"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weightE == e, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            API_NAME, "groupList length", std::to_string(e),
            (std::string("groupList length must be equal to the first dimension of the single weight tensor, got ") +
             std::to_string(weightE))
                .c_str()));

    return ACLNN_SUCCESS;
}

aclnnStatus CheckViewShape(const aclTensor* tensor, const char* name, const op::Shape& expected)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        tensor->GetViewShape() == expected, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            API_NAME, name, op::ToString(tensor->GetViewShape()).GetString(),
            (std::string("the shape of ") + name + " must be " + op::ToString(expected).GetString()).c_str()));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckShape(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                       const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                       const aclTensor* outputScale, bool transposeWeight, bool activation = false)
{
    const int64_t m = x->GetViewShape().GetDim(0);
    const int64_t k = x->GetViewShape().GetDim(1);
    const int64_t e = groupList->GetViewShape().GetDim(0);
    const bool multi = (*weight)[0]->GetViewShape().GetDimNum() == MATRIX_2D_RANK;
    const size_t axis = multi ? 0 : 1;
    const auto& first = (*weight)[0]->GetViewShape();
    const int64_t n = first.GetDim(axis + (transposeWeight ? 0 : 1));
    const bool fp4 = (*weight)[0]->GetDataType() == DataType::DT_FLOAT4_E2M1 ||
                     (*weight)[0]->GetDataType() == DataType::DT_FLOAT4_E1M2;
    CHECK_RET(CheckLogicalDimensions(m, k, e, multi ? e : first.GetDim(0), n, fp4, activation) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    const int64_t outN = n / gmm_swiglu_quant_v3::SWIGLU_SPLIT_FACTOR;
    CHECK_RET(CheckViewShape(xScale, "xScale", {m, Ops::Base::CeilDiv(k, MX_SCALE_GROUP_SIZE), MX_SCALE_PAIR_SIZE}) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckViewShape(output, "output", {m, outN}) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    if (outputScale != nullptr) {
        CHECK_RET(
            CheckViewShape(outputScale, "outputScale",
                           {m, Ops::Base::CeilDiv(outN, MX_SCALE_GROUP_SIZE), MX_SCALE_PAIR_SIZE}) == ACLNN_SUCCESS,
            ACLNN_ERR_PARAM_INVALID);
    }
    for (size_t i = 0; i < weight->Size(); ++i) {
        const int64_t rows = transposeWeight ? n : k;
        const int64_t cols = transposeWeight ? k : n;
        const int64_t ks = Ops::Base::CeilDiv(k, MX_SCALE_GROUP_SIZE);
        op::Shape ws = multi ? op::Shape({rows, cols}) : op::Shape({e, rows, cols});
        op::Shape ss = multi ? (transposeWeight ? op::Shape({n, ks, MX_SCALE_PAIR_SIZE}) :
                                                  op::Shape({ks, n, MX_SCALE_PAIR_SIZE})) :
                               (transposeWeight ? op::Shape({e, n, ks, MX_SCALE_PAIR_SIZE}) :
                                                  op::Shape({e, ks, n, MX_SCALE_PAIR_SIZE}));
        CHECK_RET(CheckViewShape((*weight)[i], "weight", ws) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckViewShape((*weightScale)[i], "weightScale", ss) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
        const int64_t c0 = fp4 ? NZ_FP4_C0 : NZ_FP8_C0;
        const int64_t n1 = Ops::Base::CeilDiv(cols, c0), k1 = Ops::Base::CeilDiv(rows, NZ_K0);
        op::Shape storage = multi ? op::Shape({n1, k1, NZ_K0, c0}) : op::Shape({e, n1, k1, NZ_K0, c0});
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            (*weight)[i]->GetStorageShape() == storage, ACLNN_ERR_PARAM_INVALID,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(API_NAME, "weight storageShape",
                                                  op::ToString((*weight)[i]->GetStorageShape()).GetString(),
                                                  op::ToString(storage).GetString()));
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckA8W4Inputs(const aclTensor* x, const aclTensorList* weight, const aclTensor* smoothScale,
                            const aclTensor* groupList, bool transposeWeight)
{
    const bool isMxA8W4 = IsMxA8W4(x->GetDataType(), (*weight)[0]->GetDataType());
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isMxA8W4 || (weight->Size() == 1 && (*weight)[0]->GetViewShape().GetDimNum() == MATRIX_3D_RANK),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weight", "MX A8W4 requires one batched weight tensor"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isMxA8W4 || x->GetViewShape().GetDim(X_K_DIM) % gmm_swiglu_quant_v3::MXFP4_K_ALIGN == 0,
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "x", "MX A8W4 requires K divisible by 128"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isMxA8W4 || transposeWeight ||
            ((*weight)[0]->GetViewShape().GetDim(BATCHED_MATRIX_ROW_DIM) == 0 &&
             (*weight)[0]->GetViewShape().GetDim(BATCHED_MATRIX_COLUMN_DIM) == 0),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weight", "MX A8W4 only supports transposed WeightNZ"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        isMxA8W4 || smoothScale == nullptr, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "smoothScale", "only MX A8W4 supports smoothScale"));
    // These inputs are dereferenced as GM by the A8W4 kernel. Contiguous is not an H2D guarantee.
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isMxA8W4 || groupList->GetPlacement() == op::TensorPlacement::kOnDeviceHbm, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "groupList", "MX A8W4 requires device HBM memory"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !isMxA8W4 || smoothScale == nullptr || smoothScale->GetPlacement() == op::TensorPlacement::kOnDeviceHbm,
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "smoothScale", "MX A8W4 requires device HBM memory"));
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                        const aclTensorList* weightAssistMatrix, const aclTensor* bias, const aclTensor* xScale,
                        const aclTensor* smoothScale, const aclTensor* groupList, int64_t dequantMode,
                        int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
                        const aclIntArray* tuningConfigOptional, int64_t swigluMode, double clampLimit, double gluAlpha,
                        double gluBias, const char* roundMode, int64_t scaleAlg, double dstTypeMax,
                        const aclTensor* output, const aclTensor* outputScale, bool transposeWeight,
                        bool activation = false)
{
    CHECK_RET(CheckOptionalInputs(weightAssistMatrix, bias, tuningConfigOptional) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckGmmAttrs(dequantMode, dequantDtype, quantMode, groupListType) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(x, weight, weightScale, xScale, groupList, output, outputScale, activation) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckA8W4Inputs(x, weight, smoothScale, groupList, transposeWeight) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckSwigluAttrs(swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax,
                               activation) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510 ||
         op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_9201),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Only Ascend 950 and DAV_9201 are supported by %s.", API_NAME));
    CHECK_RET(CheckFormat(x, weight, weightScale, xScale, groupList, output, outputScale) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, weight, weightScale, xScale, groupList, output, outputScale, transposeWeight, activation) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    if (smoothScale != nullptr) {
        const op::Shape smoothExpected = {groupList->GetViewShape().GetDim(0), output->GetViewShape().GetDim(1)};
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            smoothScale->GetDataType() == DataType::DT_FLOAT &&
                smoothScale->GetStorageFormat() == op::Format::FORMAT_ND &&
                smoothScale->GetViewShape() == smoothExpected,
            ACLNN_ERR_PARAM_INVALID,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "%s requires smoothScale FLOAT ND with shape %s, got dtype=%s, format=%s, shape=%s.", API_NAME,
                    op::ToString(smoothExpected).GetString(), op::ToString(smoothScale->GetDataType()).GetString(),
                    op::ToString(smoothScale->GetStorageFormat()).GetString(),
                    op::ToString(smoothScale->GetViewShape()).GetString()));
    }
    GMM_SWIGLU_V3_CHECK_WITH_LOG(!IsMxfp4A4W4(x->GetDataType(), (*weight)[0]->GetDataType()) ||
                                     !gert::TensorPlacementUtils::IsOnHost(groupList->GetPlacement()),
                                 ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "A4W4 groupList must be backed by device memory"));
    return ACLNN_SUCCESS;
}

aclnnStatus CreateEmptyWeightAssistTensorList(const aclTensorList*& weightAssistMatrix, aclOpExecutor* executor)
{
    if (!IsEmptyTensorList(weightAssistMatrix)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    std::vector<aclTensor*> tensors;
    tensors.emplace_back(executor->AllocTensor({0}, DataType::DT_FLOAT));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        tensors[0] != nullptr, ACLNN_ERR_INNER_NULLPTR,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Create empty tensor for weightAssistMatrix failed in %s.", API_NAME));
    weightAssistMatrix = executor->AllocTensorList(tensors.data(), tensors.size());
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weightAssistMatrix != nullptr, ACLNN_ERR_INNER_NULLPTR,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Create empty weightAssistMatrix tensorList failed in %s.", API_NAME));
    return ACLNN_SUCCESS;
}

const aclTensor* PrepareContiguousNdTensor(const aclTensor* tensor, aclOpExecutor* executor)
{
    const aclTensor* contiguousTensor = l0op::Contiguous(tensor, executor);
    CHECK_RET(contiguousTensor != nullptr, nullptr);
    // Contiguous may materialize an ND scale as a default-format view.
    // Restore the ND descriptor while retaining the contiguous buffer.
    aclTensor* ndTensor =
        executor->CreateView(contiguousTensor, contiguousTensor->GetViewShape(), contiguousTensor->GetViewOffset());
    CHECK_RET(ndTensor != nullptr, nullptr);
    ndTensor->SetViewFormat(op::Format::FORMAT_ND);
    ndTensor->SetOriginalFormat(op::Format::FORMAT_ND);
    ndTensor->SetStorageFormat(op::Format::FORMAT_ND);
    ndTensor->SetStorageShape(contiguousTensor->GetStorageShape());
    return ndTensor;
}

aclnnStatus PrepareContiguousTensorList(const aclTensorList* tensorList, const aclTensorList*& newTensorList,
                                        aclOpExecutor* executor)
{
    std::vector<const aclTensor*> tensors;
    tensors.reserve(tensorList->Size());
    for (size_t index = 0; index < tensorList->Size(); ++index) {
        const aclTensor* ndTensor = PrepareContiguousNdTensor((*tensorList)[index], executor);
        CHECK_RET(ndTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        tensors.emplace_back(ndTensor);
    }
    newTensorList = executor->AllocTensorList(tensors.data(), tensors.size());
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        newTensorList != nullptr, ACLNN_ERR_INNER_NULLPTR,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Allocate contiguous tensorList failed in %s.", API_NAME));
    return ACLNN_SUCCESS;
}

aclnnStatus WrapWeightNzTensorList(const aclTensorList* weight, const aclTensorList*& wrappedWeight,
                                   aclOpExecutor* executor)
{
    std::vector<const aclTensor*> tensors;
    tensors.reserve(weight->Size());
    for (size_t index = 0; index < weight->Size(); ++index) {
        const aclTensor* inputTensor = (*weight)[index];
        const op::Shape storageShape = inputTensor->GetStorageShape();
        aclTensor* wrappedTensor =
            executor->CreateView(inputTensor, inputTensor->GetViewShape(), inputTensor->GetViewOffset());
        GMM_SWIGLU_V3_CHECK_WITH_LOG(
            wrappedTensor != nullptr, ACLNN_ERR_INNER_NULLPTR,
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Create NZ view tensor at index %zu failed in %s.", index, API_NAME));
        wrappedTensor->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
        wrappedTensor->SetOriginalFormat(inputTensor->GetViewFormat());
        wrappedTensor->SetViewShape(inputTensor->GetViewShape());
        wrappedTensor->SetStorageShape(storageShape);
        tensors.emplace_back(wrappedTensor);
    }
    wrappedWeight = executor->AllocTensorList(tensors.data(), tensors.size());
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        wrappedWeight != nullptr, ACLNN_ERR_INNER_NULLPTR,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Allocate wrapped weight tensorList failed in %s.", API_NAME));
    return ACLNN_SUCCESS;
}
aclnnStatus CheckWorkspaceStorage(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                                  const aclTensorList* weightAssistMatrix, const aclTensor* bias,
                                  const aclTensor* xScale, const aclTensor* smoothScale, const aclTensor* groupList,
                                  const aclTensor* output, const aclTensor* outputScale)
{
    CHECK_RET(gmm::CheckTensorStorageBounds(x, "GroupedMatmulSwigluQuant", "x"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorListStorageBounds(weight, "GroupedMatmulSwigluQuant", "weight"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorListStorageBounds(weightScale, "GroupedMatmulSwigluQuant", "weightScale"),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorListStorageBounds(weightAssistMatrix, "GroupedMatmulSwigluQuant", "weightAssistMatrix"),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(bias, "GroupedMatmulSwigluQuant", "bias"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(xScale, "GroupedMatmulSwigluQuant", "xScale"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(smoothScale, "GroupedMatmulSwigluQuant", "smoothScale"),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(groupList, "GroupedMatmulSwigluQuant", "groupList"),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(output, "GroupedMatmulSwigluQuant", "output"), ACLNN_ERR_PARAM_INVALID);
    if (outputScale != nullptr) {
        CHECK_RET(gmm::CheckTensorStorageBounds(outputScale, "GroupedMatmulSwigluQuant", "outputScale"),
                  ACLNN_ERR_PARAM_INVALID);
    }

    return ACLNN_SUCCESS;
}

aclnnStatus PrepareQuantInputs(const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList,
                               const aclTensor* smoothScale, const aclTensorList* normalizedWeight,
                               const aclTensorList* normalizedWeightScale, aclOpExecutor* executor,
                               const aclTensor*& xForOp, const aclTensor*& xScaleForOp,
                               const aclTensor*& groupListForOp, const aclTensor*& smoothScaleForOp,
                               const aclTensorList*& weightScaleForOp, const aclTensorList*& weightForOp)
{
    const bool isMxA8W4 = IsMxA8W4(x->GetDataType(), (*normalizedWeight)[0]->GetDataType());
    xForOp = isMxA8W4 ? PrepareContiguousNdTensor(x, executor) : l0op::Contiguous(x, executor);
    xScaleForOp = isMxA8W4 ? PrepareContiguousNdTensor(xScale, executor) : l0op::Contiguous(xScale, executor);
    groupListForOp = isMxA8W4 ? PrepareContiguousNdTensor(groupList, executor) : l0op::Contiguous(groupList, executor);
    CHECK_RET(xForOp != nullptr && xScaleForOp != nullptr && groupListForOp != nullptr, ACLNN_ERR_INNER_NULLPTR);
    smoothScaleForOp = nullptr;
    if (smoothScale != nullptr) {
        smoothScaleForOp = PrepareContiguousNdTensor(smoothScale, executor);
        CHECK_RET(smoothScaleForOp != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    weightScaleForOp = nullptr;
    CHECK_RET(PrepareContiguousTensorList(normalizedWeightScale, weightScaleForOp, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    weightForOp = nullptr;
    CHECK_RET(WrapWeightNzTensorList(normalizedWeight, weightForOp, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

bool IsLegacyA4W4Bf16Output(const aclTensor* x, const aclTensorList* weight, const aclTensor* output)
{
    return x != nullptr && weight != nullptr && weight->Size() == gmm_swiglu_quant_v3::SINGLE_TENSOR_SIZE &&
           (*weight)[0] != nullptr && output != nullptr && output->GetDataType() == DataType::DT_BF16 &&
           x->GetDataType() == DataType::DT_FLOAT4_E2M1 && (*weight)[0]->GetDataType() == DataType::DT_FLOAT4_E2M1;
}

aclnnStatus CopyQuantOutputs(const std::tuple<const aclTensor*, const aclTensor*>& result, aclTensor* output,
                             aclTensor* outputScale, aclOpExecutor* executor)
{
    const aclTensor* outputResult = l0op::ViewCopy(std::get<0>(result), output, executor);
    CHECK_RET(outputResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (outputScale != nullptr) {
        const aclTensor* outputScaleResult =
            l0op::ViewCopy(std::get<OUTPUT_SCALE_RESULT_INDEX>(result), outputScale, executor);
        CHECK_RET(outputScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

aclnnStatus ExecuteQuant(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightAssistMatrix,
                         const aclTensor* bias, int64_t dequantMode, int64_t dequantDtype, int64_t quantMode,
                         int64_t groupListType, int64_t swigluMode, double clampLimit, double gluAlpha, double gluBias,
                         const char* roundMode, int64_t scaleAlg, double dstTypeMax, aclTensor* output,
                         aclTensor* outputScale, bool transposeWeight, aclOpExecutor* executor, const aclTensor* xForOp,
                         const aclTensor* xScaleForOp, const aclTensor* groupListForOp,
                         const aclTensor* smoothScaleForOp, const aclTensorList* weightScaleForOp,
                         const aclTensorList* weightForOp)
{
    if (IsLegacyA4W4Bf16Output(x, weight, output)) {
        const aclTensor* activationOut = l0op::GroupedMatmulActivation(
            xForOp, xScaleForOp, groupListForOp, weightForOp, weightScaleForOp, nullptr, dequantMode, dequantDtype,
            "swiglu", groupListType, nullptr, swigluMode, static_cast<float>(clampLimit), static_cast<float>(gluAlpha),
            static_cast<float>(gluBias), transposeWeight, executor);
        CHECK_RET(activationOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return CopyQuantOutputs(std::make_tuple(activationOut, nullptr), output, outputScale, executor);
    }

    const aclTensorList* weightAssistForOp = weightAssistMatrix;
    CHECK_RET(CreateEmptyWeightAssistTensorList(weightAssistForOp, executor) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
    const char* effectiveRoundMode =
        (roundMode == nullptr || roundMode[0] == '\0') ? gmm_swiglu_quant_v3::DEFAULT_ROUND_MODE : roundMode;
    const auto result = l0op::GroupedMatmulSwigluQuantV2(
        xForOp, weightForOp, weightScaleForOp, xScaleForOp, weightAssistForOp, bias, smoothScaleForOp, groupListForOp,
        dequantMode, dequantDtype, quantMode, static_cast<int64_t>(output->GetDataType()), transposeWeight,
        groupListType, nullptr, swigluMode, static_cast<float>(clampLimit), static_cast<float>(gluAlpha),
        static_cast<float>(gluBias), effectiveRoundMode, scaleAlg, static_cast<float>(dstTypeMax), executor);
    CHECK_RET(result != std::tuple(nullptr, nullptr), ACLNN_ERR_INNER_NULLPTR);

    return CopyQuantOutputs(result, output, outputScale, executor);
}

aclnnStatus RunQuant(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightAssistMatrix,
                     const aclTensor* bias, const aclTensor* xScale, const aclTensor* smoothScale,
                     const aclTensor* groupList, int64_t dequantMode, int64_t dequantDtype, int64_t quantMode,
                     int64_t groupListType, int64_t swigluMode, double clampLimit, double gluAlpha, double gluBias,
                     const char* roundMode, int64_t scaleAlg, double dstTypeMax, aclTensor* output,
                     aclTensor* outputScale, bool transposeWeight, const aclTensorList* normalizedWeight,
                     const aclTensorList* normalizedWeightScale, aclOpExecutor* executor)
{
    const aclTensor *xForOp = nullptr, *xScaleForOp = nullptr, *groupListForOp = nullptr, *smoothScaleForOp = nullptr;
    const aclTensorList *weightScaleForOp = nullptr, *weightForOp = nullptr;
    CHECK_RET(PrepareQuantInputs(x, xScale, groupList, smoothScale, normalizedWeight, normalizedWeightScale, executor,
                                 xForOp, xScaleForOp, groupListForOp, smoothScaleForOp, weightScaleForOp,
                                 weightForOp) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    return ExecuteQuant(x, weight, weightAssistMatrix, bias, dequantMode, dequantDtype, quantMode, groupListType,
                        swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax, output, outputScale,
                        transposeWeight, executor, xForOp, xScaleForOp, groupListForOp, smoothScaleForOp,
                        weightScaleForOp, weightForOp);
}

aclnnStatus CheckHif4Dtypes(const aclTensor* xScale, const aclTensor* weightScale, const aclTensor* output,
                            const aclTensor* outputScale, const aclTensor* groupList, bool dual)
{
    const auto scaleType = dual ? Ops::Transformer::DT_HIFLOAT4_SCALE : DataType::DT_FLOAT8_E8M0;
    const struct {
        const aclTensor* tensor;
        const char* name;
        DataType dtype;
    } checks[] = {{xScale, "xScale", scaleType},
                  {weightScale, "weightScale", Ops::Transformer::DT_HIFLOAT4_SCALE},
                  {outputScale, "outputScale", scaleType},
                  {groupList, "groupList", DataType::DT_INT64},
                  {output, "output", dual ? Ops::Transformer::DT_HIFLOAT4 : DataType::DT_FLOAT8_E4M3FN}};
    for (const auto& check : checks) {
        GMM_SWIGLU_V3_CHECK_WITH_LOG(check.tensor->GetDataType() == check.dtype, ACLNN_ERR_PARAM_INVALID,
                                     OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                                         API_NAME, check.name, op::ToString(check.tensor->GetDataType()).GetString(),
                                         op::ToString(check.dtype).GetString()));
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHif4Shapes(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                            const aclTensor* xScale, const aclTensor* groupList, const aclTensor* output,
                            const aclTensor* outputScale, bool dual)
{
    const int64_t m = x->GetViewShape().GetDim(0), k = x->GetViewShape().GetDim(1);
    const int64_t e = groupList->GetViewShape().GetDim(0), n = (*weight)[0]->GetViewShape().GetDim(1);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        m >= 0 && (dual || m > 0), ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "M", "must be nonnegative; mixed HIF4 requires positive M"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        k > FP4_MIN_K_EXCLUSIVE && k % EVEN_DIVISOR == 0 && (dual || k % HIF4_MIXED_K_ALIGN == 0),
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            API_NAME, "K", "must be even and greater than 2; mixed HIF4 requires K aligned to 32"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        n >= HIF4_N_ALIGN && n % HIF4_N_ALIGN == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "N", "must be at least 128 and aligned to 128"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        e >= MIN_GROUP_NUM && e <= gmm_swiglu_quant_v3::MAX_GROUP_NUM, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "groupList", "length must be in [1, 1024]"));
    const int64_t ks = Ops::Base::CeilDiv(k, MX_SCALE_GROUP_SIZE);
    const int64_t factor = dual ? HIF4_SCALE_PAIR_SIZE : MX_SCALE_PAIR_SIZE;
    const int64_t outN = n / gmm_swiglu_quant_v3::SWIGLU_SPLIT_FACTOR;
    CHECK_RET(CheckViewShape((*weight)[0], "weight", {e, n, k}) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckViewShape((*weightScale)[0], "weightScale", {e, n, ks, HIF4_SCALE_PAIR_SIZE}) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckViewShape(xScale, "xScale", {m, ks, factor}) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckViewShape(output, "output", {m, outN}) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckViewShape(outputScale, "outputScale", {m, Ops::Base::CeilDiv(outN, MX_SCALE_GROUP_SIZE), factor}) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    const op::Shape nzShape = {e, Ops::Base::CeilDiv(k, NZ_FP4_C0), Ops::Base::CeilDiv(n, NZ_K0), NZ_K0, NZ_FP4_C0};
    GMM_SWIGLU_V3_CHECK_WITH_LOG((*weight)[0]->GetStorageShape() == nzShape, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weight storageShape",
                                                                          "invalid transposed HIF4 NZ storage"));
    return ACLNN_SUCCESS;
}

// Called only by WeightNzV3: keep the shared activation and A5 contracts unchanged.
aclnnStatus CheckHif4Inputs(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                            const aclTensorList* weightAssistMatrix, const aclTensor* bias, const aclTensor* xScale,
                            const aclTensor* smoothScale, const aclTensor* groupList, int64_t dequantMode,
                            int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
                            const aclIntArray* tuningConfig, int64_t swigluMode, double clampLimit, double gluAlpha,
                            double gluBias, const char* roundMode, int64_t scaleAlg, double dstTypeMax,
                            const aclTensor* output, const aclTensor* outputScale, bool transposeWeight)
{
    const bool dual = x->GetDataType() == Ops::Transformer::DT_HIFLOAT4;
    const int64_t mode = dual ? HIF4_QUANT_MODE : gmm_swiglu_quant_v3::QUANT_MODE_MX;
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_9201, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "platform", "HIFLOAT4 V3 requires DAV_9201"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(dual || IsMxfp8(x->GetDataType()), ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                     API_NAME, "x", "must be FLOAT8_E4M3FN or HIFLOAT4 for HIFLOAT4 weight"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weight->Size() == 1 && (*weight)[0]->GetViewShape().GetDimNum() == MATRIX_3D_RANK && transposeWeight,
        ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weight", "requires one batched transposed weight"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        weightScale->Size() == 1, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "weightScale", "requires one batched scale tensor"));
    CHECK_RET(CheckOptionalInputs(weightAssistMatrix, bias, tuningConfig) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(dequantMode == mode, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                     API_NAME, "dequantMode", "mixed HIF4 requires 2; dual HIF4 requires 3"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        quantMode == mode, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "quantMode", "mixed HIF4 requires 2; dual HIF4 requires 3"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        dequantDtype == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "dequantDtype", "must be ACL_FLOAT (0)"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(groupListType == 0 || groupListType == 1, ACLNN_ERR_PARAM_INVALID,
                                 OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "groupListType", "must be 0 or 1"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        scaleAlg == 0, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "scaleAlg", "HIF4 weight supports only scaleAlg 0"));
    CHECK_RET(CheckSwigluAttrs(swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax, false) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHif4Dtypes(xScale, (*weightScale)[0], output, outputScale, groupList, dual) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, weight, weightScale, xScale, groupList, output, outputScale) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHif4Shapes(x, weight, weightScale, xScale, groupList, output, outputScale, dual) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        groupList->GetPlacement() == op::TensorPlacement::kOnDeviceHbm, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "groupList", "HIF4 requires device HBM memory"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        smoothScale == nullptr, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "smoothScale", "HIF4 requires nullptr"));
    return ACLNN_SUCCESS;
}

aclnnStatus ValidateQuantInputs(const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
                                const aclTensorList* weightAssistMatrix, const aclTensor* bias, const aclTensor* xScale,
                                const aclTensor* smoothScale, const aclTensor* groupList, int64_t dequantMode,
                                int64_t dequantDtype, int64_t quantMode, int64_t groupListType,
                                const aclIntArray* tuningConfigOptional, int64_t swigluMode, double clampLimit,
                                double gluAlpha, double gluBias, const char* roundMode, int64_t scaleAlg,
                                double dstTypeMax, aclTensor* output, aclTensor* outputScale, aclOpExecutor* executor,
                                bool& transposeWeight, const aclTensorList*& normalizedWeight,
                                const aclTensorList*& normalizedWeightScale)
{
    // Reject invalid ranks before transpose normalization or any internal operator.
    CHECK_RET(CheckDimensionNumbers(x, weight, weightScale, xScale, groupList, output, outputScale) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeAndTranspose(API_NAME, x, weight, weightScale, transposeWeight) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(NormalizeMXTranspose(weight, weightScale, transposeWeight, normalizedWeight, normalizedWeightScale,
                                   executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    if ((*weight)[0]->GetDataType() == Ops::Transformer::DT_HIFLOAT4) {
        return CheckHif4Inputs(x, normalizedWeight, normalizedWeightScale, weightAssistMatrix, bias, xScale,
                               smoothScale, groupList, dequantMode, dequantDtype, quantMode, groupListType,
                               tuningConfigOptional, swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg,
                               dstTypeMax, output, outputScale, transposeWeight);
    }
    const bool legacyBf16 = IsLegacyA4W4Bf16Output(x, weight, output);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        !legacyBf16 || op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510, ACLNN_ERR_PARAM_INVALID,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "output", "MXFP4 BF16 output requires Ascend 950"));
    CHECK_RET(CheckParams(x, normalizedWeight, normalizedWeightScale, weightAssistMatrix, bias, xScale, smoothScale,
                          groupList, dequantMode, dequantDtype, quantMode, groupListType, tuningConfigOptional,
                          swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax, output,
                          outputScale, transposeWeight, legacyBf16) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

} // namespace

namespace gmm_activation {
aclnnStatus PrepareInputs(const char* opName, const aclTensor* x, const aclTensor* xScale, const aclTensor* groupList,
                          const aclTensorList* weight, const aclTensorList* weightScale, int64_t groupListType,
                          const aclIntArray* tuningConfig, int64_t swigluMode, double clampLimit, double gluAlpha,
                          double gluBias, aclTensor* y, aclOpExecutor* executor, PreparedInputs& inputs)
{
    // Use the same storage, shape, scale and layout validation as WeightNzV3.
    CHECK_RET(gmm::CheckTensorStorageBounds(x, opName, "x"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(xScale, opName, "xScale"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(groupList, opName, "groupList"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorListStorageBounds(weight, opName, "weight"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorListStorageBounds(weightScale, opName, "weightScale"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckTensorStorageBounds(y, opName, "y"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckOutputContiguous(y, opName, "y"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeAndTranspose(opName, x, weight, weightScale, inputs.transposeWeight) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    const aclTensorList* normalizedWeight = nullptr;
    const aclTensorList* normalizedScale = nullptr;
    CHECK_RET(NormalizeMXTranspose(weight, weightScale, inputs.transposeWeight, normalizedWeight, normalizedScale,
                                   executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckParams(x, normalizedWeight, normalizedScale, nullptr, nullptr, xScale, nullptr, groupList,
                          gmm_swiglu_quant_v3::QUANT_MODE_MX, gmm_swiglu_quant_v3::DEQUANT_DTYPE_FLOAT,
                          gmm_swiglu_quant_v3::QUANT_MODE_MX, groupListType, tuningConfig, swigluMode, clampLimit,
                          gluAlpha, gluBias, "rint", 0, 0.0, y, nullptr, inputs.transposeWeight, true) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    inputs.x = l0op::Contiguous(x, executor);
    inputs.xScale = l0op::Contiguous(xScale, executor);
    inputs.groupList = l0op::Contiguous(groupList, executor);
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        inputs.x != nullptr && inputs.xScale != nullptr && inputs.groupList != nullptr, ACLNN_ERR_INNER_NULLPTR,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                "Prepare contiguous x, xScale or groupList for GroupedMatmulActivation failed in %s.", API_NAME));
    CHECK_RET(PrepareContiguousTensorList(normalizedScale, inputs.weightScale, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(WrapWeightNzTensorList(normalizedWeight, inputs.weight, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace gmm_activation

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize(
    const aclTensor* x, const aclTensorList* weight, const aclTensorList* weightScale,
    const aclTensorList* weightAssistMatrix, const aclTensor* bias, const aclTensor* xScale,
    const aclTensor* smoothScale, const aclTensor* groupList, int64_t dequantMode, int64_t dequantDtype,
    int64_t quantMode, int64_t groupListType, const aclIntArray* tuningConfigOptional, int64_t swigluMode,
    double clampLimit, double gluAlpha, double gluBias, const char* roundMode, int64_t scaleAlg, double dstTypeMax,
    aclTensor* output, aclTensor* outputScale, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    const bool legacyBf16 = IsLegacyA4W4Bf16Output(x, weight, output);
    aclnnStatus status = gmm_swiglu_quant_api_check::CheckRequiredInputs(
        API_NAME, x, weight, weightScale, xScale, groupList, output, outputScale,
        legacyBf16 ? gmm_swiglu_quant_v3::SINGLE_TENSOR_SIZE : 0, !legacyBf16);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    CHECK_RET(CheckWorkspaceStorage(x, weight, weightScale, weightAssistMatrix, bias, xScale, smoothScale, groupList,
                                    output, outputScale) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmm::CheckOutputContiguous(output, API_NAME, "output"), ACLNN_ERR_PARAM_INVALID);

    // Initialize DFX before the executor captures the API name and profiling context.
    L2_DFX_PHASE_1(aclnnGroupedMatmulSwigluQuantWeightNzV3,
                   DFX_IN(x, weight, weightScale, weightAssistMatrix, bias, xScale, smoothScale, groupList, dequantMode,
                          dequantDtype, quantMode, groupListType, tuningConfigOptional, swigluMode, clampLimit,
                          gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax),
                   DFX_OUT(output, outputScale));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    bool transposeWeight = false;
    const aclTensorList *normalizedWeight = nullptr, *normalizedWeightScale = nullptr;
    status = ValidateQuantInputs(x, weight, weightScale, weightAssistMatrix, bias, xScale, smoothScale, groupList,
                                 dequantMode, dequantDtype, quantMode, groupListType, tuningConfigOptional, swigluMode,
                                 clampLimit, gluAlpha, gluBias, roundMode, scaleAlg, dstTypeMax, output, outputScale,
                                 uniqueExecutor.get(), transposeWeight, normalizedWeight, normalizedWeightScale);
    CHECK_RET(status == ACLNN_SUCCESS, status);

    // Empty outputs still require complete pointer, attribute and metadata validation.
    if (output->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    CHECK_RET(RunQuant(x, weight, weightAssistMatrix, bias, xScale, smoothScale, groupList, dequantMode, dequantDtype,
                       quantMode, groupListType, swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg,
                       dstTypeMax, output, outputScale, transposeWeight, normalizedWeight, normalizedWeightScale,
                       uniqueExecutor.get()) == ACLNN_SUCCESS,
              ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    aclrtStream stream)
{
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        executor != nullptr, ACLNN_ERR_PARAM_NULLPTR,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(EXECUTE_API_NAME, "executor", "executor must not be nullptr"));
    GMM_SWIGLU_V3_CHECK_WITH_LOG(
        workspaceSize == 0 || workspace != nullptr, ACLNN_ERR_PARAM_NULLPTR,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(EXECUTE_API_NAME, "workspace",
                                                 "workspace must not be nullptr when workspaceSize is greater than 0"));
    L2_DFX_PHASE_2(aclnnGroupedMatmulSwigluQuantWeightNzV3);
    const aclnnStatus status = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    CHECK_COND(status == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "Failed to launch GroupedMatmulSwigluQuantWeightNzV3 on AI Core (status=%d, workspace=%lu bytes).",
               static_cast<int>(status), static_cast<unsigned long>(workspaceSize));
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
