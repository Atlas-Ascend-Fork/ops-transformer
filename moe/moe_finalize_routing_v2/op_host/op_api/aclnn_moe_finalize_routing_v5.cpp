/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_moe_finalize_routing_v5.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "op_api/op_api_def.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "external/aclnn_kernels/aclnn_platform.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_log.h"
#include "moe_finalize_routing_v2.h"
#include "moe_finalize_routing_common.h"
#include "common/include/op_host/op_const_def_transformer.h"

using namespace op;

// scalesOptional holds the routing weights of shape (NUM_ROWS, K) and must be 2D.
constexpr size_t SCALES_DIM_NUM = 2;
// A dropless expandedX is 2D (R, H); a drop/pad one is 3D (E, C, H).
constexpr size_t DROPLESS_EXPANDED_X_DIM_NUM = 2;
// Two packed 4-bit elements (FLOAT4_E2M1 and HIFLOAT4) share one byte.
constexpr int64_t PACKED_FP4_PER_BYTE = 2;
// dropPadMode ranges from 0 (dropless, row major) to 3 (drop/pad, column major).
constexpr int64_t DROP_PAD_MODE_MAX = 3;
// An expert range is a list of two values, and [-1, -1] means that the range is unset.
constexpr size_t EXPERT_RANGE_LIST_SIZE = 2;
constexpr int64_t EXPERT_RANGE_UNSET = -1;

// K of quantized inputs follows the same rule as the operator infershape / tiling: it is dim 1 of the
// scalesOptional shape when scalesOptional is provided (an explicit k greater than 1 must equal it), and k
// otherwise (k must be positive). The result is used by the shape checks of the aclnn layer only.
// Resolves K of a quantized input into resolvedK and reports the parameter that is actually wrong:
// scales when its rank or dim 1 is invalid, and k when its value does not agree with scales or is not positive.
// Returns ACLNN_SUCCESS, or ACLNN_ERR_PARAM_INVALID with an error log.
static aclnnStatus CheckQuantizedK(const aclTensor* scalesOptional, int64_t k, int64_t& resolvedK)
{
    constexpr const char* apiName = "aclnnMoeFinalizeRoutingV5";
    if (scalesOptional == nullptr) {
        resolvedK = k;
        if (k <= 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, "k", std::to_string(k).c_str(),
                                                  "k must be positive when scales is not provided.");
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    }
    const auto& scalesShape = scalesOptional->GetViewShape();
    if (scalesShape.GetDimNum() != SCALES_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(apiName, "scales", std::to_string(scalesShape.GetDimNum()).c_str(), "2D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    resolvedK = scalesShape.GetDim(1);
    if (resolvedK <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, "scales", std::to_string(resolvedK).c_str(),
                                              "dim 1 of scales must be positive.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (k > 1 && k != resolvedK) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, "k", std::to_string(k).c_str(),
                                              "k must equal dim 1 of scales when k is greater than 1.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// An expert range is unset when it is nullptr, empty or [-1, -1]. Special experts are not supported by quantized
// inputs, so all three ranges must be unset for them.
static bool IsUnsetExpertRange(const aclIntArray* range)
{
    if (range == nullptr || range->Size() == 0) {
        return true;
    }
    if (range->Size() != EXPERT_RANGE_LIST_SIZE) {
        return false;
    }
    const int64_t* values = range->GetData();
    return values != nullptr && values[0] == EXPERT_RANGE_UNSET && values[1] == EXPERT_RANGE_UNSET;
}

// Physical rows of expandedX: dim0 for a 2D tensor and E*C for a 3D tensor. E*C is computed with an overflow
// check so that a product that overflows is never used.
static bool GetPhysicalRows(const aclTensor* expandedX, int64_t& rows)
{
    const auto& shape = expandedX->GetViewShape();
    rows = shape.GetDim(0);
    return shape.GetDimNum() == DROPLESS_EXPANDED_X_DIM_NUM ||
           !__builtin_mul_overflow(shape.GetDim(0), shape.GetDim(1), &rows);
}

static aclnnStatus CheckMx4BufferShapes(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                        const aclTensor* bias, const aclTensor* expandedXScale, int64_t mode, int64_t k)
{
    const auto& expandedShape = expandedX->GetViewShape();
    const auto h = expandedShape.GetDim(expandedShape.GetDimNum() - 1);
    const auto indexCount = expandedRowIdx->GetViewShape().GetDim(0);
    CHECK_RET(h > 0 && h % PACKED_FP4_PER_BYTE == 0 && indexCount >= 0 && indexCount % k == 0, ACLNN_ERR_PARAM_INVALID);
    const auto n = indexCount / k;
    const auto rowsPerExpert = MoeFinalizeRoutingCheck::IsExpandedX3D(mode) ? expandedShape.GetDim(1) : 1;
    int64_t rows;
    CHECK_RET(expandedShape.GetDim(0) >= 0 && rowsPerExpert >= 0 &&
                  !__builtin_mul_overflow(expandedShape.GetDim(0), rowsPerExpert, &rows) && (n == 0 || rows > 0),
              ACLNN_ERR_PARAM_INVALID);
    constexpr int64_t blockSize = 64;
    constexpr int64_t scalePairSize = 2;
    const int64_t blocks = h / blockSize + (h % blockSize != 0);
    CHECK_RET((expandedXScale->GetViewShape() == op::Shape{rows, blocks, scalePairSize}), ACLNN_ERR_PARAM_INVALID);

    const auto biasRows = bias == nullptr ? 0 : bias->GetViewShape().GetDim(0);
    int64_t bytes;
    CHECK_RET((bias == nullptr || biasRows > 0) && !__builtin_mul_overflow(rows, h / PACKED_FP4_PER_BYTE, &bytes) &&
                  !__builtin_mul_overflow(rows, blocks * scalePairSize, &bytes) &&
                  !__builtin_mul_overflow(n, h, &bytes) && !__builtin_mul_overflow(bytes, sizeof(uint16_t), &bytes) &&
                  !__builtin_mul_overflow(indexCount, sizeof(int32_t), &bytes) &&
                  !__builtin_mul_overflow(biasRows, h, &bytes) &&
                  !__builtin_mul_overflow(bytes, sizeof(uint16_t), &bytes),
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckMx8BufferShapes(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                        const aclTensor* bias, const aclTensor* expandedXScale, int64_t k)
{
    const auto& expandedShape = expandedX->GetViewShape();
    const auto h = expandedShape.GetDim(expandedShape.GetDimNum() - 1);
    const auto indexCount = expandedRowIdx->GetViewShape().GetDim(0);
    // H is not required to be a multiple of 32: the kernel pads H up to the 32-element
    // block (see IsHFullLoad) and the tail block owns a single scale.
    // expanded_x_scale shares physical rows with expanded_x (same layout as the MXFP8 scale output of
    // moe_init_routing_v3): (R, CeilAlign(CeilDiv(H, 32), 2)), where R is dim0 of a 2D expanded_x or E*C
    // of a 3D one. R may be smaller than NUM_ROWS*K; routes pointing beyond R are skipped.
    constexpr int64_t blockSize = 32;
    constexpr int64_t scaleAlign = 2;
    CHECK_RET(h > 0 && indexCount >= 0 && indexCount % k == 0, ACLNN_ERR_PARAM_INVALID);
    const int64_t blocks = h / blockSize + (h % blockSize != 0);
    const int64_t stride = (blocks + scaleAlign - 1) / scaleAlign * scaleAlign;
    int64_t rows = 0;
    CHECK_RET(GetPhysicalRows(expandedX, rows) && rows > 0, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET((expandedXScale->GetViewShape() == op::Shape{rows, stride}), ACLNN_ERR_PARAM_INVALID);

    const auto biasRows = bias == nullptr ? 0 : bias->GetViewShape().GetDim(0);
    int64_t bytes;
    CHECK_RET((bias == nullptr || biasRows > 0) && !__builtin_mul_overflow(rows, h, &bytes) &&
                  !__builtin_mul_overflow(rows, stride, &bytes) &&
                  !__builtin_mul_overflow(indexCount, sizeof(int32_t), &bytes) &&
                  !__builtin_mul_overflow(biasRows, h, &bytes) &&
                  !__builtin_mul_overflow(bytes, sizeof(uint16_t), &bytes),
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckMx4(const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* x1,
                            const aclTensor* x2, const aclTensor* bias, const aclTensor* scales,
                            const aclTensor* expertIdx, const aclTensor* expandedXScale, const aclTensor* out,
                            int64_t mode, int64_t k)
{
    using namespace MoeFinalizeRoutingCheck;
    OP_CHECK_NULL(expandedXScale, return ACLNN_ERR_PARAM_NULLPTR);
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    CHECK_RET(arch == Ops::Base::DAV_3510 || arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202,
              ACLNN_ERR_PARAM_INVALID);
    // The routing weights scales and the dequantization scale expandedXScale are two different inputs. They are
    // passed to the common checks separately so that an error names the parameter that is actually wrong.
    CHECK_RET(CheckDtypeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, out, true,
                              DataType::DT_FLOAT8_E8M0, expandedXScale) &&
                  CheckFormatValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr,
                                   nullptr, nullptr, out, mode, true, expandedXScale),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(scales == nullptr ||
                  (scales->GetDataType() == DataType::DT_FLOAT && scales->GetStorageFormat() == Format::FORMAT_ND),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(op::IsContiguous(expandedX) && op::IsContiguous(expandedXScale) && op::IsContiguous(out),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(mode >= 0 && mode <= DROP_PAD_MODE_MAX && k > 0 && (x2 == nullptr || x1 != nullptr) &&
                  (bias == nullptr || expertIdx != nullptr),
              ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShapeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr, nullptr,
                              nullptr, out, mode, k),
              ACLNN_ERR_PARAM_INVALID);

    return CheckMx4BufferShapes(expandedX, expandedRowIdx, bias, expandedXScale, mode, k);
}

static aclnnStatus CheckMx8(const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* x1,
                            const aclTensor* x2, const aclTensor* bias, const aclTensor* scales,
                            const aclTensor* expertIdx, const aclTensor* expandedXScale, const aclTensor* out,
                            int64_t mode, int64_t k)
{
    using namespace MoeFinalizeRoutingCheck;
    OP_CHECK_NULL(expandedXScale, return ACLNN_ERR_PARAM_NULLPTR);
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    CHECK_RET(arch == Ops::Base::DAV_3510 || arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202,
              ACLNN_ERR_PARAM_INVALID);
    // The routing weights scales and the dequantization scale expandedXScale are two different inputs. They are
    // passed to the common checks separately so that an error names the parameter that is actually wrong.
    CHECK_RET(CheckDtypeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, out, true,
                              DataType::DT_FLOAT8_E8M0, expandedXScale) &&
                  CheckFormatValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr,
                                   nullptr, nullptr, out, mode, true, expandedXScale),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(scales == nullptr ||
                  (scales->GetDataType() == DataType::DT_FLOAT && scales->GetStorageFormat() == Format::FORMAT_ND),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(op::IsContiguous(expandedX) && op::IsContiguous(expandedXScale) && op::IsContiguous(out),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(mode >= 0 && mode <= DROP_PAD_MODE_MAX && k > 0 && (x2 == nullptr || x1 != nullptr) &&
                  (bias == nullptr || expertIdx != nullptr),
              ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShapeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr, nullptr,
                              nullptr, out, mode, k),
              ACLNN_ERR_PARAM_INVALID);

    return CheckMx8BufferShapes(expandedX, expandedRowIdx, bias, expandedXScale, k);
}

static aclnnStatus CheckHif4BufferShapes(const aclTensor* expandedX, const aclTensor* expandedRowIdx,
                                         const aclTensor* bias, const aclTensor* expandedXScale, int64_t k)
{
    const auto& expandedShape = expandedX->GetViewShape();
    const auto h = expandedShape.GetDim(expandedShape.GetDimNum() - 1);
    const auto indexCount = expandedRowIdx->GetViewShape().GetDim(0);
    constexpr int64_t blockSize = 64;
    CHECK_RET(h > 0 && h % blockSize == 0 && indexCount >= 0 && indexCount % k == 0, ACLNN_ERR_PARAM_INVALID);
    // expanded_x_scale shares physical rows with expanded_x: (R, H / 64), where R is dim0 of a 2D expanded_x or
    // E*C of a 3D one. Routes pointing outside [0, R) are skipped together with their scales.
    int64_t rows = 0;
    CHECK_RET(GetPhysicalRows(expandedX, rows), ACLNN_ERR_PARAM_INVALID);
    // Tiling requires NUM_ROWS > 0, so an empty index (NUM_ROWS == 0) always fails downstream. Reject it here
    // to stay consistent with infershape and tiling.
    const int64_t numRows = indexCount / k;
    CHECK_RET(rows > 0 && numRows > 0, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET((expandedXScale->GetViewShape() == op::Shape{rows, h / blockSize}), ACLNN_ERR_PARAM_INVALID);

    const auto biasRows = bias == nullptr ? 0 : bias->GetViewShape().GetDim(0);
    // The byte counts of the inputs and the output are checked in separate variables, so that the product of one
    // item is not overwritten by the next. Each item is computed from the size of a single element or row and
    // then multiplied by the row count, with an overflow check on every multiplication.
    int64_t expandedXBytes;
    int64_t scaleRowBytes;
    int64_t scaleBytes;
    int64_t outBytes;
    int64_t indexBytes;
    int64_t biasBytes;
    CHECK_RET((bias == nullptr || biasRows > 0) &&
                  !__builtin_mul_overflow(rows, h / PACKED_FP4_PER_BYTE, &expandedXBytes) &&
                  !__builtin_mul_overflow(h / blockSize, static_cast<int64_t>(sizeof(uint32_t)), &scaleRowBytes) &&
                  !__builtin_mul_overflow(rows, scaleRowBytes, &scaleBytes) &&
                  !__builtin_mul_overflow(numRows, h, &outBytes) &&
                  !__builtin_mul_overflow(outBytes, static_cast<int64_t>(sizeof(uint16_t)), &outBytes) &&
                  !__builtin_mul_overflow(indexCount, static_cast<int64_t>(sizeof(int32_t)), &indexBytes) &&
                  !__builtin_mul_overflow(biasRows, h, &biasBytes) &&
                  !__builtin_mul_overflow(biasBytes, static_cast<int64_t>(sizeof(uint16_t)), &biasBytes),
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckHif4(const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* x1,
                             const aclTensor* x2, const aclTensor* bias, const aclTensor* scales,
                             const aclTensor* expertIdx, const aclTensor* expandedXScale, const aclTensor* out,
                             int64_t mode, int64_t k)
{
    using namespace MoeFinalizeRoutingCheck;
    OP_CHECK_NULL(expandedXScale, return ACLNN_ERR_PARAM_NULLPTR);
    // HIFLOAT4 only runs on Ascend 960
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    CHECK_RET(arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202, ACLNN_ERR_PARAM_INVALID);
    // The dequantization scale of HIFLOAT4 is Float32; the other dtype rules are the same as quantized inputs
    // The routing weights scales and the dequantization scale expandedXScale are two different inputs. They are
    // passed to the common checks separately so that an error names the parameter that is actually wrong.
    CHECK_RET(CheckDtypeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, out, true, DataType::DT_FLOAT,
                              expandedXScale) &&
                  CheckFormatValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr,
                                   nullptr, nullptr, out, mode, true, expandedXScale),
              ACLNN_ERR_PARAM_INVALID);
    // scales carries the optional BFloat16 routing weights
    CHECK_RET(scales == nullptr ||
                  (scales->GetDataType() == DataType::DT_BF16 && scales->GetStorageFormat() == Format::FORMAT_ND),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(op::IsContiguous(expandedX) && op::IsContiguous(expandedXScale) && op::IsContiguous(out),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(mode >= 0 && mode <= DROP_PAD_MODE_MAX && k > 0 && (x2 == nullptr || x1 != nullptr) &&
                  (bias == nullptr || expertIdx != nullptr),
              ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShapeValid(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, nullptr, nullptr, nullptr,
                              nullptr, out, mode, k),
              ACLNN_ERR_PARAM_INVALID);

    return CheckHif4BufferShapes(expandedX, expandedRowIdx, bias, expandedXScale, k);
}

static aclnnStatus CheckV5(const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* x1Optional,
                           const aclTensor* x2Optional, const aclTensor* biasOptional, const aclTensor* scalesOptional,
                           const aclTensor* expertIdxOptional, const aclTensor* xOptional,
                           const aclTensor* alpha1Optional, const aclTensor* alpha2Optional, const aclTensor* vOptional,
                           const aclTensor* expandedXScaleOptional, const aclTensor* out, int64_t dropPadMode,
                           int64_t k)
{
    CHECK_RET(MoeFinalizeRoutingCheck::CheckNotNull(expandedX, expandedRowIdx, out), ACLNN_ERR_PARAM_NULLPTR);
    if (expandedX->GetDataType() == DataType::DT_FLOAT4_E2M1) {
        return CheckMx4(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                        expertIdxOptional, expandedXScaleOptional, out, dropPadMode, k);
    }
    if (MoeFinalizeRoutingCheck::IsMx8Dtype(expandedX)) {
        return CheckMx8(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                        expertIdxOptional, expandedXScaleOptional, out, dropPadMode, k);
    }
    if (static_cast<ge::DataType>(expandedX->GetDataType()) == Ops::Transformer::DT_HIFLOAT4) {
        return CheckHif4(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                         expertIdxOptional, expandedXScaleOptional, out, dropPadMode, k);
    }
    if (MoeFinalizeRoutingCheck::Is310P()) {
        return MoeFinalizeRoutingCheck::CheckParams310P(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional,
                                                        scalesOptional, expertIdxOptional, out, dropPadMode);
    } else if (MoeFinalizeRoutingCheck::IsCommonValidationChip()) {
        auto ret = MoeFinalizeRoutingCheck::CheckParams(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional,
                                                        scalesOptional, expertIdxOptional, xOptional, alpha1Optional,
                                                        alpha2Optional, vOptional, out, dropPadMode);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        CHECK_RET(MoeFinalizeRoutingCheck::CheckConstExpertDtype(expandedX, xOptional, alpha1Optional, alpha2Optional,
                                                                 vOptional),
                  ACLNN_ERR_PARAM_INVALID);
        return ACLNN_SUCCESS;
    }
    return ACLNN_SUCCESS;
}

struct V5Inputs {
    const aclTensor* expandedX;
    const aclTensor* expandedRowIdx;
    const aclTensor* x1;
    const aclTensor* x2;
    const aclTensor* bias;
    const aclTensor* scales;
    const aclTensor* expertIdx;
    const aclTensor* x;
    const aclTensor* alpha1;
    const aclTensor* alpha2;
    const aclTensor* v;
    const aclTensor* expandedXScale;
};

static aclnnStatus PrepareV5Inputs(V5Inputs& inputs, aclOpExecutor* executor)
{
    // FLOAT4_E2M1 and HIFLOAT4 are packed 4-bit types and do not support l0op::Contiguous; the checks above
    // have already required these inputs to be contiguous.
    const auto expandedXDtype = inputs.expandedX->GetDataType();
    if (expandedXDtype != DataType::DT_FLOAT4_E2M1 &&
        static_cast<ge::DataType>(expandedXDtype) != Ops::Transformer::DT_HIFLOAT4) {
        inputs.expandedX = l0op::Contiguous(inputs.expandedX, executor);
        CHECK_RET(inputs.expandedX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    for (auto tensor : {&inputs.expandedRowIdx, &inputs.x1, &inputs.x2, &inputs.bias, &inputs.scales, &inputs.expertIdx,
                        &inputs.x, &inputs.alpha1, &inputs.alpha2, &inputs.v, &inputs.expandedXScale}) {
        if (*tensor != nullptr) {
            *tensor = l0op::Contiguous(*tensor, executor);
            CHECK_RET(*tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMoeFinalizeRoutingV5GetWorkspaceSize(
    const aclTensor* expandedX, const aclTensor* expandedRowIdx, const aclTensor* x1Optional,
    const aclTensor* x2Optional, const aclTensor* biasOptional, const aclTensor* scalesOptional,
    const aclTensor* expertIdxOptional, const aclTensor* xOptional, const aclTensor* alpha1Optional,
    const aclTensor* alpha2Optional, const aclTensor* vOptional, const aclTensor* expandedXScaleOptional,
    int64_t dropPadMode, const aclIntArray* zeroExpertRange, const aclIntArray* copyExpertRange,
    const aclIntArray* constantExpertRange, int64_t k, const aclTensor* out, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    const bool isMx4 = expandedX != nullptr && expandedX->GetDataType() == DataType::DT_FLOAT4_E2M1;
    const bool isMx8 = expandedX != nullptr && MoeFinalizeRoutingCheck::IsMx8Dtype(expandedX);
    const bool isQuantized = isMx4 || isMx8;
    // Like quantized inputs, HIFLOAT4 passes the dequantization scale in expandedXScaleOptional, and scales
    // holds the optional routing weights.
    const bool isHif4 =
        expandedX != nullptr && static_cast<ge::DataType>(expandedX->GetDataType()) == Ops::Transformer::DT_HIFLOAT4;
    const bool usesDequantScale = isQuantized || isHif4;
    const aclTensor* dequantScale = usesDequantScale ? expandedXScaleOptional : nullptr;
    int64_t resolvedK = k;
    if (usesDequantScale) {
        CHECK_RET(CheckQuantizedK(scalesOptional, k, resolvedK) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    }
    L2_DFX_PHASE_1(aclnnMoeFinalizeRoutingV5,
                   DFX_IN(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional,
                          expertIdxOptional, xOptional, alpha1Optional, alpha2Optional, vOptional, dequantScale,
                          dropPadMode, zeroExpertRange, copyExpertRange, constantExpertRange, k),
                   DFX_OUT(out));

    OP_CHECK(!usesDequantScale || (xOptional == nullptr && alpha1Optional == nullptr && alpha2Optional == nullptr &&
                                   vOptional == nullptr && IsUnsetExpertRange(zeroExpertRange) &&
                                   IsUnsetExpertRange(copyExpertRange) && IsUnsetExpertRange(constantExpertRange)),
             OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnMoeFinalizeRoutingV5", "special expert tensors and ranges",
                                                      "MXFP4, MXFP8 and HIFLOAT4 do not support zero, copy or constant "
                                                      "experts. "
                                                      "Special expert tensors must be nullptr and ranges must be "
                                                      "nullptr, empty, or [-1, -1]."),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret =
        CheckV5(expandedX, expandedRowIdx, x1Optional, x2Optional, biasOptional, scalesOptional, expertIdxOptional,
                xOptional, alpha1Optional, alpha2Optional, vOptional, dequantScale, out, dropPadMode, resolvedK);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    V5Inputs inputs{expandedX,         expandedRowIdx, x1Optional,     x2Optional,     biasOptional, scalesOptional,
                    expertIdxOptional, xOptional,      alpha1Optional, alpha2Optional, vOptional,    dequantScale};
    ret = PrepareV5Inputs(inputs, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // k is passed to the operator as an attribute unchanged, as on the non-quantized path; the operator
    // infershape and tiling resolve K by the same rule.
    auto out_ = l0op::MoeFinalizeRoutingV2(inputs.expandedX, inputs.expandedRowIdx, inputs.x1, inputs.x2, inputs.bias,
                                           inputs.scales, inputs.expertIdx, inputs.x, inputs.alpha1, inputs.alpha2,
                                           inputs.v, inputs.expandedXScale, dropPadMode, zeroExpertRange,
                                           copyExpertRange, constantExpertRange, k, out, uniqueExecutor.get());
    CHECK_RET(out_ != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyOutResult = l0op::ViewCopy(out_, out, uniqueExecutor.get());
    CHECK_RET(viewCopyOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

ACLNN_API aclnnStatus aclnnMoeFinalizeRoutingV5(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMoeFinalizeRoutingV5);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
