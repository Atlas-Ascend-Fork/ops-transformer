/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_FINALIZE_ROUTING_COMMON_H
#define MOE_FINALIZE_ROUTING_COMMON_H

#include "log/log.h"
#include <string>
#include <utility>
#include <vector>
#include "aclnn_kernels/common/op_error_check.h"
#include "op_host/util/op_const_def.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "opdev/format_utils.h"

using namespace op;

namespace MoeFinalizeRoutingCheck {

static inline bool Is310P()
{
    return GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2002;
}

static inline bool IsCommonValidationChip()
{
    return Ops::Transformer::AclnnUtil::IsRegbase() || GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201;
}

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_X = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16, op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_X_310P = {op::DataType::DT_FLOAT16,
                                                                              op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_QUANT_AUX = {op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_ROW_IDX = {op::DataType::DT_INT32};

static inline bool IsMx8Dtype(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }
    auto dtype = tensor->GetDataType();
    return dtype == op::DataType::DT_FLOAT8_E4M3FN || dtype == op::DataType::DT_FLOAT8_E5M2;
}

static inline bool CheckNotNull(const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* out)
{
    OP_CHECK_NULL(expandedX, return false);
    OP_CHECK_NULL(expandedRowIdx, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                   const aclTensor* x1Optional, const aclTensor* x2Optional,
                                   const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                   const aclTensor* expertIdxOptional, const aclTensor* out, bool isQuantized = false,
                                   op::DataType dequantScaleDtype = op::DataType::DT_FLOAT8_E8M0,
                                   const aclTensor* expandedXScale = nullptr)
{
    const auto& auxTypes = isQuantized ? DTYPE_SUPPORT_LIST_QUANT_AUX : DTYPE_SUPPORT_LIST_X;
    if (expandedX != nullptr && !isQuantized && expandedX->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedX, DTYPE_SUPPORT_LIST_X, return false);
    }
    if (expandedRowIdx != nullptr && (isQuantized || expandedRowIdx->GetViewShape().GetShapeSize() != 0)) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedRowIdx, DTYPE_SUPPORT_LIST_ROW_IDX, return false);
    }
    // x1 / x2 / bias are always BF16 for quantized inputs. For non-quantized inputs they must be in the common
    // dtype whitelist and have the same dtype as expandedX.
    for (const aclTensor* aux : {x1Optional, x2Optional, biasOptional}) {
        if (aux != nullptr && (isQuantized || aux->GetViewShape().GetShapeSize() != 0)) {
            OP_CHECK_DTYPE_NOT_SUPPORT(aux, auxTypes, return false);
            if (!isQuantized) {
                OP_CHECK_DTYPE_NOT_SAME(expandedX, aux, return false);
            }
        }
    }
    // scalesOptional and expandedXScale are two different inputs:
    //   scalesOptional holds the routing weights. For non-quantized inputs it must be in the common dtype
    //   whitelist. For quantized inputs its dtype depends on the input type (FLOAT32 for MXFP4 / MXFP8 and
    //   BFLOAT16 for HIFLOAT4); the caller checks it, so it is not checked here.
    //   expandedXScale is the dequantization scale of quantized inputs, and its dtype must be dequantScaleDtype
    //   (FLOAT8_E8M0 for MXFP4 / MXFP8 and FLOAT32 for HIFLOAT4).
    if (scalesOptional != nullptr && !isQuantized && scalesOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalesOptional, DTYPE_SUPPORT_LIST_X, return false);
    }
    if (expandedXScale != nullptr) {
        const std::initializer_list<op::DataType> dequantScaleTypes = {dequantScaleDtype};
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedXScale, dequantScaleTypes, return false);
    }
    if (expertIdxOptional != nullptr && (isQuantized || expertIdxOptional->GetViewShape().GetShapeSize() != 0)) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expertIdxOptional, DTYPE_SUPPORT_LIST_ROW_IDX, return false);
    }
    // The output is always BF16 for quantized inputs. For non-quantized inputs it must be in the common dtype
    // whitelist and have the same dtype as expandedX.
    if (out != nullptr && (isQuantized || out->GetViewShape().GetShapeSize() != 0)) {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, auxTypes, return false);
        if (!isQuantized) {
            OP_CHECK_DTYPE_NOT_SAME(expandedX, out, return false);
        }
    }
    return true;
}

static inline bool CheckDtypeValid310P(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                       const aclTensor* x1Optional, const aclTensor* x2Optional,
                                       const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                       const aclTensor* expertIdxOptional, const aclTensor* out)
{
    if (expandedX != nullptr && expandedX->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedX, DTYPE_SUPPORT_LIST_X_310P, return false);
    }
    if (expandedRowIdx != nullptr && expandedRowIdx->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expandedRowIdx, DTYPE_SUPPORT_LIST_ROW_IDX, return false);
    }
    if (x1Optional != nullptr && x1Optional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(x1Optional, DTYPE_SUPPORT_LIST_X_310P, return false);
        OP_CHECK_DTYPE_NOT_SAME(expandedX, x1Optional, return false);
    }
    if (x2Optional != nullptr && x2Optional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(x2Optional, DTYPE_SUPPORT_LIST_X_310P, return false);
        OP_CHECK_DTYPE_NOT_SAME(expandedX, x2Optional, return false);
    }
    if (biasOptional != nullptr && biasOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(biasOptional, DTYPE_SUPPORT_LIST_X_310P, return false);
        OP_CHECK_DTYPE_NOT_SAME(expandedX, biasOptional, return false);
    }
    if (scalesOptional != nullptr && scalesOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalesOptional, DTYPE_SUPPORT_LIST_X_310P, return false);
    }
    if (expertIdxOptional != nullptr && expertIdxOptional->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(expertIdxOptional, DTYPE_SUPPORT_LIST_ROW_IDX, return false);
    }
    if (out != nullptr && out->GetViewShape().GetShapeSize() != 0) {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_X_310P, return false);
        OP_CHECK_DTYPE_NOT_SAME(expandedX, out, return false);
    }
    return true;
}

static inline bool CheckConstExpertDtype(const aclTensor* expandedX, const aclTensor* xOptional,
                                         const aclTensor* alpha1Optional, const aclTensor* alpha2Optional,
                                         const aclTensor* vOptional, bool isQuantized = false)
{
    const auto& types = isQuantized ? DTYPE_SUPPORT_LIST_QUANT_AUX : DTYPE_SUPPORT_LIST_X;
    const aclTensor* extras[] = {xOptional, alpha1Optional, alpha2Optional, vOptional};
    for (const auto* tensor : extras) {
        if (tensor != nullptr && (isQuantized || tensor->GetViewShape().GetShapeSize() != 0)) {
            OP_CHECK_DTYPE_NOT_SUPPORT(tensor, types, return false);
            if (!isQuantized) {
                OP_CHECK_DTYPE_NOT_SAME(expandedX, tensor, return false);
            }
        }
    }
    return true;
}

static inline bool IsExpandedX3D(int64_t dropPadMode)
{
    return dropPadMode != 0 && dropPadMode != 2;
}

static inline bool CheckFormatValid(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                    const aclTensor* x1Optional, const aclTensor* x2Optional,
                                    const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                    const aclTensor* expertIdxOptional, const aclTensor* xOptional,
                                    const aclTensor* alpha1Optional, const aclTensor* alpha2Optional,
                                    const aclTensor* vOptional, const aclTensor* out, int64_t dropPadMode,
                                    bool isQuantized = false, const aclTensor* expandedXScale = nullptr)
{
    bool expandedXIs3D = !isQuantized && IsExpandedX3D(dropPadMode);
    if (expandedX != nullptr && (isQuantized || expandedX->GetViewShape().GetShapeSize() != 0)) {
        op::Format format = isQuantized ? expandedX->GetViewFormat() : expandedX->GetStorageFormat();
        // aclnn converts the format of 3D tensors to NCL
        bool isSupportedFormat = format == op::Format::FORMAT_ND || (expandedXIs3D && format == op::Format::FORMAT_NCL);
        if (!isSupportedFormat) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                "MoeFinalizeRoutingV2", "expanded_x",
                std::string(op::ToString(format).GetString()) + ", " + std::string(expandedXIs3D ? " and NCL" : ""),
                "expandedX format is " + std::string(op::ToString(format).GetString()) + ", only ND" +
                    std::string(expandedXIs3D ? " and NCL" : "") + " is supported.");
            return false;
        }
    }
    // scales and expandedXScale are two different inputs and are given separate names, so that an error points
    // to the one that is actually wrong.
    std::vector<std::pair<const aclTensor*, const char*>> tensors = {{expandedRowIdx, "expandedRowIdx"},
                                                                     {x1Optional, "x1"},
                                                                     {x2Optional, "x2"},
                                                                     {biasOptional, "bias"},
                                                                     {scalesOptional, "scales"},
                                                                     {expertIdxOptional, "expertIdx"},
                                                                     {xOptional, "x"},
                                                                     {alpha1Optional, "alpha1"},
                                                                     {alpha2Optional, "alpha2"},
                                                                     {vOptional, "v"},
                                                                     {out, "out"},
                                                                     {expandedXScale, "expandedXScale"}};
    for (size_t i = 0; i < tensors.size(); ++i) {
        const aclTensor* tensor = tensors[i].first;
        if (tensor == nullptr || (!isQuantized && tensor->GetViewShape().GetShapeSize() == 0)) {
            continue;
        }
        // Quantized inputs are judged by the view format (a packed 4-bit input has no contiguous storage format)
        // and the others by the storage format. The log prints the format that is actually compared.
        const auto format = isQuantized ? tensor->GetViewFormat() : tensor->GetStorageFormat();
        if (format != op::Format::FORMAT_ND) {
            const std::string name(tensors[i].second);
            const std::string formatName(op::ToString(format).GetString());
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                "MoeFinalizeRoutingV2", tensors[i].second, name + ", " + formatName,
                "Tensor " + name + " format is " + formatName + ", only ND format is supported.");
            return false;
        }
    }
    return true;
}

static inline bool CheckShapeValid(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                   const aclTensor* x1Optional, const aclTensor* x2Optional,
                                   const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                   const aclTensor* expertIdxOptional, const aclTensor* xOptional,
                                   const aclTensor* alpha1Optional, const aclTensor* alpha2Optional,
                                   const aclTensor* vOptional, const aclTensor* out, int64_t dropPadMode,
                                   int64_t quantK = 0, int64_t constantRows = 0)
{
    size_t expandedXDimNum = expandedX->GetViewShape().GetDimNum();
    if (IsExpandedX3D(dropPadMode)) {
        if (expandedXDimNum != 3) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("MoeFinalizeRoutingV2", "expanded_x, drop_pad_mode",
                                                     "expandedX should be 3D when dropPadMode is " +
                                                         std::to_string(dropPadMode) + ", but got " +
                                                         std::to_string(expandedXDimNum) + "D.");
            return false;
        }
    } else {
        if (expandedXDimNum != 2) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("MoeFinalizeRoutingV2", "expanded_x, drop_pad_mode",
                                                     "expandedX should be 2D when dropPadMode is " +
                                                         std::to_string(dropPadMode) + ", but got " +
                                                         std::to_string(expandedXDimNum) + "D.");
            return false;
        }
    }
    if (expandedRowIdx->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("MoeFinalizeRoutingV2", "expanded_row_idx",
                                                 std::to_string(expandedRowIdx->GetViewShape().GetDimNum()),
                                                 "expandedRowIdx should be 1D, but got " +
                                                     std::to_string(expandedRowIdx->GetViewShape().GetDimNum()) + "D.");
        return false;
    }
    const bool isQuantized = quantK > 0;
    const int64_t rows = isQuantized ? expandedRowIdx->GetViewShape().GetDim(0) / quantK : 0;
    const int64_t width = expandedX->GetViewShape().GetDim(expandedXDimNum - 1);
    struct OptionalShape {
        const aclTensor* tensor;
        const char* name;
        int64_t rows;
        int64_t cols;
    };
    const OptionalShape optional2D[] = {{x1Optional, "x1", rows, width},
                                        {x2Optional, "x2", rows, width},
                                        {biasOptional, "bias", -1, width},
                                        {scalesOptional, "scales", rows, quantK},
                                        {expertIdxOptional, "expertIdx", rows, quantK},
                                        {xOptional, "x", rows, width},
                                        {alpha1Optional, "alpha1", constantRows, width},
                                        {alpha2Optional, "alpha2", constantRows, width},
                                        {vOptional, "v", constantRows, width}};
    for (const auto& item : optional2D) {
        if (item.tensor == nullptr || (!isQuantized && item.tensor->GetViewShape().GetShapeSize() == 0)) {
            continue;
        }
        const auto& shape = item.tensor->GetViewShape();
        if (shape.GetDimNum() != 2) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("MoeFinalizeRoutingV2", item.name,
                                                     std::to_string(shape.GetDimNum()),
                                                     "Tensor " + std::string(item.name) + " should be 2D, but got " +
                                                         std::to_string(shape.GetDimNum()) + "D.");
            return false;
        }
        if (isQuantized && ((item.rows >= 0 && shape.GetDim(0) != item.rows) || shape.GetDim(1) != item.cols)) {
            return false;
        }
    }
    if (out->GetViewShape().GetDimNum() != 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "MoeFinalizeRoutingV2", "out", std::to_string(out->GetViewShape().GetDimNum()),
            "out should be 2D, but got " + std::to_string(out->GetViewShape().GetDimNum()) + "D.");
        return false;
    }
    return !isQuantized || out->GetViewShape() == op::Shape{rows, width};
}

static inline aclnnStatus CheckParams(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                      const aclTensor* x1Optional, const aclTensor* x2Optional,
                                      const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                      const aclTensor* expertIdxOptional, const aclTensor* xOptional,
                                      const aclTensor* alpha1Optional, const aclTensor* alpha2Optional,
                                      const aclTensor* vOptional, const aclTensor* out, int64_t dropPadMode)
{
    CHECK_RET(CheckNotNull(expandedX, expandedRowIdx, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                              expertIdxOptional, out),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckFormatValid(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                         expertIdxOptional, xOptional, alpha1Optional, alpha2Optional, vOptional, out, dropPadMode),
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckShapeValid(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                        expertIdxOptional, xOptional, alpha1Optional, alpha2Optional, vOptional, out, dropPadMode),
        ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckParams310P(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                          const aclTensor* x1Optional, const aclTensor* x2Optional,
                                          const aclTensor* biasOptional, const aclTensor* scalesOptional,
                                          const aclTensor* expertIdxOptional, const aclTensor* out, int64_t dropPadMode)
{
    CHECK_RET(CheckNotNull(expandedX, expandedRowIdx, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid310P(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                                  expertIdxOptional, out),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormatValid(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                               expertIdxOptional, nullptr, nullptr, nullptr, nullptr, out, dropPadMode),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                              expertIdxOptional, nullptr, nullptr, nullptr, nullptr, out, dropPadMode),
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace MoeFinalizeRoutingCheck

#endif // MOE_FINALIZE_ROUTING_COMMON_H
