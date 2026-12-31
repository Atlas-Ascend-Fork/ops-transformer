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
 * \file moe_finalize_routing_v2_ops.cc
 * \brief
 */
#include <string>
#include <utility>
#include <vector>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "platform/platform_info.h"
#include "common/include/op_host/op_const_def_transformer.h"

using namespace ge;
namespace ops {
static const size_t INDEX_IN_EXPANDED_X = 0;
static const size_t INDEX_IN_EXPANDED_ROW_IDX = 1;
static const size_t INDEX_IN_SKIP1 = 2;
static const size_t INDEX_IN_SKIP2 = 3;
static const size_t INDEX_IN_BIAS = 4;
static const size_t INDEX_IN_SCALES = 5;
static const size_t INDEX_IN_EXPERT_IDX = 6;
static constexpr size_t INDEX_IN_EXPANDED_X_SCALE = 11;
static constexpr int64_t MXFP4_BLOCK_SIZE = 64;
static constexpr int64_t MXFP8_SCALE_BLOCK_SIZE = 32;
static constexpr int64_t MXFP8_SCALE_ALIGN = 2;
static constexpr int64_t HIF4_BLOCK_SIZE = 64;
static constexpr size_t INDEX_OUT = 0;
static constexpr size_t SHAPE_SIZE = 2;
static constexpr size_t INPUT_NUM = 7;
// 形状需要与输出前两维一致的输入个数：x1、x2、bias、scales、expert_idx
static constexpr size_t OPTIONAL_2D_INPUT_NUM = 5;
static constexpr size_t ATTR_DROP_PAD_MODE = 0;
static constexpr size_t ATTR_ZERO_EXPERT_RANGE_IDX = 1;
static constexpr size_t ATTR_COPY_EXPERT_RANGE_IDX = 2;
static constexpr size_t ATTR_CONSTANT_EXPERT_RANGE_IDX = 3;
static constexpr size_t ATTR_K = 4;
static constexpr int64_t VALUE_MODE_0 = 0;
static constexpr int64_t VALUE_MODE_1 = 1;
static constexpr int64_t VALUE_MODE_2 = 2;
static constexpr int64_t VALUE_MODE_3 = 3;
constexpr int64_t UNKNOWN_DIM_VALUE_ = -1;
constexpr int64_t UNKNOWN_RANK_DIM_VALUE_ = -2;

static inline bool IsMx8Type(const DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}

static bool IsValidShape(int64_t shape1, int64_t shape2, int64_t shape3 = UNKNOWN_DIM_VALUE_,
                         int64_t shape4 = UNKNOWN_DIM_VALUE_)
{
    int64_t knownDim = UNKNOWN_DIM_VALUE_;
    for (const auto dim : {shape1, shape2, shape3, shape4}) {
        if (dim == UNKNOWN_DIM_VALUE_) {
            continue;
        }
        if (knownDim != UNKNOWN_DIM_VALUE_ && knownDim != dim) {
            return false;
        }
        knownDim = dim;
    }
    return true;
}

static inline bool IsUnknownRank(const gert::Shape* check_shape)
{
    return check_shape->GetDimNum() == 1 && check_shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE_;
}

static inline bool IsUnknownShape(const gert::Shape* check_shape)
{
    for (size_t i = 0; i < check_shape->GetDimNum(); i++) {
        if (check_shape->GetDim(i) == UNKNOWN_DIM_VALUE_) {
            return true;
        }
    }
    return false;
}

inline ge::graphStatus SetAllUnknownDim(gert::Shape* outShape)
{
    outShape->SetDimNum(0);
    outShape->AppendDim(UNKNOWN_DIM_VALUE_);
    outShape->AppendDim(UNKNOWN_DIM_VALUE_);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus SetUnknownRank(gert::Shape* outShape)
{
    outShape->SetDimNum(0);
    outShape->AppendDim(UNKNOWN_RANK_DIM_VALUE_);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckExpandedXShape(const gert::InferShapeContext* context, int64_t dropPadMode,
                                           gert::Shape* outShape, const gert::Shape** outExpandedXShape,
                                           int64_t* outLastDim, bool& earlyReturn, bool isQuantized)
{
    earlyReturn = false;
    const gert::Shape* expandedXShape = context->GetInputShape(INDEX_IN_EXPANDED_X);
    OP_CHECK_IF(expandedXShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "expanded_x"),
                return ge::GRAPH_FAILED);
    if (IsUnknownRank(expandedXShape)) {
        if (isQuantized) {
            *outExpandedXShape = expandedXShape;
            return ge::GRAPH_SUCCESS;
        }
        SetUnknownRank(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    if (!isQuantized && IsUnknownShape(expandedXShape)) {
        SetAllUnknownDim(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    const size_t expandedXShapeSize = expandedXShape->GetDimNum();

    OP_CHECK_IF((dropPadMode == VALUE_MODE_0 || dropPadMode == VALUE_MODE_2) && expandedXShapeSize != SHAPE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context->GetNodeName(), "expanded_x", std::to_string(expandedXShapeSize).c_str(),
                    "The expanded_x of input should be 2D tensor when drop_pad_mode is 0 or 2."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((dropPadMode == VALUE_MODE_1 || dropPadMode == VALUE_MODE_3) && expandedXShapeSize != SHAPE_SIZE + 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context->GetNodeName(), "expanded_x", std::to_string(expandedXShapeSize).c_str(),
                    "The expanded_x of input should be 3D tensor when drop_pad_mode is 1 or 3."),
                return ge::GRAPH_FAILED);
    *outLastDim = expandedXShape->GetDim(expandedXShapeSize - 1);
    *outExpandedXShape = expandedXShape;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckExpandedRowIdxShape(const gert::InferShapeContext* context, gert::Shape* outShape,
                                                const gert::Shape** outRowIdxShape, bool& earlyReturn, bool isQuantized)
{
    earlyReturn = false;
    const gert::Shape* expandedRowIdxShape = context->GetInputShape(INDEX_IN_EXPANDED_ROW_IDX);
    OP_CHECK_IF(expandedRowIdxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "expanded_row_idx"),
                return ge::GRAPH_FAILED);
    if (IsUnknownRank(expandedRowIdxShape)) {
        if (isQuantized) {
            *outRowIdxShape = expandedRowIdxShape;
            return ge::GRAPH_SUCCESS;
        }
        SetUnknownRank(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    if (!isQuantized && IsUnknownShape(expandedRowIdxShape)) {
        SetAllUnknownDim(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(expandedRowIdxShape->GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "expanded_row_idx",
                                             std::to_string(expandedRowIdxShape->GetDimNum()).c_str(), "1D"),
                return ge::GRAPH_FAILED);
    *outRowIdxShape = expandedRowIdxShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOptionalInputShape(const gert::InferShapeContext* context, size_t inputIndex,
                                               const char* inputName, gert::Shape* outShape,
                                               const gert::Shape** outInputShape, bool& earlyReturn)
{
    earlyReturn = false;
    const gert::Tensor* tensor = context->GetOptionalInputTensor(inputIndex);
    *outInputShape = nullptr;
    if (tensor == nullptr || tensor->GetShapeSize() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    *outInputShape = context->GetOptionalInputShape(inputIndex);
    if (IsUnknownRank(*outInputShape)) {
        SetUnknownRank(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    if (IsUnknownShape(*outInputShape)) {
        SetAllUnknownDim(outShape);
        earlyReturn = true;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF((*outInputShape)->GetDimNum() != SHAPE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), inputName,
                                             std::to_string((*outInputShape)->GetDimNum()).c_str(), "2D"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckCrossInputConsistency(const gert::InferShapeContext* context, int64_t dropPadMode,
                                                  int64_t lastDimExpandedX, const gert::Shape* expandedXShape,
                                                  const gert::Shape* expandedRowIdxShape,
                                                  const gert::Shape* skip1InputShape,
                                                  const gert::Shape* skip2InputShape, const gert::Shape* biasInputShape,
                                                  const gert::Shape* scalesInputShape,
                                                  const gert::Shape* expertIdxShape)
{
    const bool validColK =
        scalesInputShape == nullptr || expertIdxShape == nullptr || scalesInputShape->GetDim(1) == UNKNOWN_DIM_VALUE_ ||
        expertIdxShape->GetDim(1) == UNKNOWN_DIM_VALUE_ || scalesInputShape->GetDim(1) == expertIdxShape->GetDim(1);
    OP_CHECK_IF(!validColK,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "scales and expert_idx", "invalid",
                                                       "The dim 1 of scales and expert_idx should be same."),
                return ge::GRAPH_FAILED);

    int64_t skip2Row = skip2InputShape != nullptr ? skip2InputShape->GetDim(0) : -1;
    int64_t skip1Row = skip1InputShape != nullptr ? skip1InputShape->GetDim(0) : -1;
    int64_t scaleRow = scalesInputShape != nullptr ? scalesInputShape->GetDim(0) : -1;
    int64_t expertIdxRow = expertIdxShape != nullptr ? expertIdxShape->GetDim(0) : -1;
    OP_CHECK_IF(
        !IsValidShape(skip1Row, skip2Row, scaleRow, expertIdxRow),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "skip1, skip2, scales and expert_idx", "invalid",
                                               "The dim 0 of skip1, skip2, scales and expert_idx should be same."),
        return ge::GRAPH_FAILED);

    int64_t skip2Col = skip2InputShape != nullptr ? skip2InputShape->GetDim(1) : -1;
    int64_t skip1Col = skip1InputShape != nullptr ? skip1InputShape->GetDim(1) : -1;
    int64_t biasCol = biasInputShape != nullptr ? biasInputShape->GetDim(1) : -1;
    OP_CHECK_IF(!IsValidShape(skip1Col, skip2Col, lastDimExpandedX, biasCol),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "skip1, skip2, bias and expanded_x", "invalid",
                    "The dim 1 of skip1, skip2, bias and last dim of expanded_x should be same."),
                return ge::GRAPH_FAILED);

    if (dropPadMode == VALUE_MODE_0 || dropPadMode == VALUE_MODE_2) {
        bool validDim = expandedRowIdxShape->GetDim(0) == -1 || expandedXShape->GetDim(0) == -1 ||
                        (expandedRowIdxShape->GetDim(0) == expandedXShape->GetDim(0));
        OP_CHECK_IF(!validDim,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), "expanded_x and expanded_row_idx", "invalid",
                        "The dim 0 of expanded_x and expanded_row_idx should be same when drop_pad_mode is 0."),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MoeCopyShapeInput2OutputWithIdx(gert::InferShapeContext* context, int64_t k)
{
    auto outShape = context->GetOutputShape(INDEX_OUT);
    outShape->SetDimNum(0);
    const gert::Shape* expandedXInputShape = context->GetInputShape(INDEX_IN_EXPANDED_X);
    const gert::Shape* expandedSrcToDstRowInputShape = context->GetInputShape(INDEX_IN_EXPANDED_ROW_IDX);
    const gert::Shape* scalesInputShape = context->GetOptionalInputShape(INDEX_IN_SCALES);
    int64_t valueDim0 = expandedSrcToDstRowInputShape->GetDim(0);
    if (scalesInputShape != nullptr) {
        valueDim0 = scalesInputShape->GetDim(0);
    } else if (k > 0) {
        valueDim0 = valueDim0 / k;
    }
    outShape->AppendDim(valueDim0);
    outShape->AppendDim(expandedXInputShape->GetDim(expandedXInputShape->GetDimNum() - 1));
    return ge::GRAPH_SUCCESS;
}

// 量化输入（MXFP4 / MXFP8 / HIFLOAT4）的辅助输入形状检查，只检查已知维，未知维留到运行期由 tiling 校验：
//   x1、x2 为 (NUM_ROWS, H)；scales、expert_idx 为 (NUM_ROWS, K)；bias 只检查列宽为 H，行数为专家数，不在此检查。
// NUM_ROWS 为索引长度除以 K。不检查 expanded_x 的物理行数与索引长度的关系：量化输入的物理行数可以小于
// 索引长度，指向 [0, R) 之外的路由会被跳过。
static ge::graphStatus CheckQuantizedAuxShapes(const gert::InferShapeContext* context, int64_t numRows, int64_t k,
                                               int64_t h, const gert::Shape* skip1InputShape,
                                               const gert::Shape* skip2InputShape, const gert::Shape* biasInputShape,
                                               const gert::Shape* scalesInputShape, const gert::Shape* expertIdxShape)
{
    const auto check = [context](const gert::Shape* shape, const char* name, int64_t rows, int64_t cols,
                                 const char* reason) {
        if (shape == nullptr || (IsValidShape(shape->GetDim(0), rows) && IsValidShape(shape->GetDim(1), cols))) {
            return true;
        }
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(*shape).c_str(),
                                              reason);
        return false;
    };
    const bool valid = check(skip1InputShape, "x1", numRows, h, "x1 must have shape (NUM_ROWS, H).") &&
                       check(skip2InputShape, "x2", numRows, h, "x2 must have shape (NUM_ROWS, H).") &&
                       check(scalesInputShape, "scales", numRows, k, "scales must have shape (NUM_ROWS, K).") &&
                       check(expertIdxShape, "expert_idx", numRows, k, "expert_idx must have shape (NUM_ROWS, K).") &&
                       check(biasInputShape, "bias", UNKNOWN_DIM_VALUE_, h, "The dim 1 of bias should be H.");
    return valid ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

// MXFP8 / HIFLOAT4 的 expanded_x 物理行数：反量化 scale 与 expanded_x 按物理行对齐，二维输入为 dim0，
// 三维 drop/pad 输入为 E*C（与 kernel 的寻址一致）。只校验已知维：动态图用 -1 表示未知维，
// 任一维未知时行数未知；两维都已知时用内置函数判断 E*C 是否溢出。
// CheckExpandedXShape 已保证 drop less 模式下为二维、drop pad 模式下为三维，这里不再判断模式。
static ge::graphStatus GetDequantPhysicalRows(const gert::InferShapeContext* context, const gert::Shape& expandedX,
                                              const char* typeName, int64_t& rows)
{
    rows = UNKNOWN_DIM_VALUE_;
    if (IsUnknownRank(&expandedX)) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t dim0 = expandedX.GetDim(0);
    if (expandedX.GetDimNum() == SHAPE_SIZE) {
        OP_CHECK_IF(dim0 < UNKNOWN_DIM_VALUE_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "expanded_x", Ops::Base::ToString(expandedX).c_str(),
                        (std::string(typeName) + " expanded_x row count must not be below -1.").c_str()),
                    return ge::GRAPH_FAILED);
        rows = dim0;
        return ge::GRAPH_SUCCESS;
    }
    const int64_t dim1 = expandedX.GetDim(1);
    OP_CHECK_IF(dim0 < UNKNOWN_DIM_VALUE_ || dim1 < UNKNOWN_DIM_VALUE_,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "expanded_x", Ops::Base::ToString(expandedX).c_str(),
                    (std::string(typeName) + " expanded_x dims must not be below -1.").c_str()),
                return ge::GRAPH_FAILED);
    int64_t physicalRows = 0;
    const bool rowsOverflow = dim0 >= 0 && dim1 >= 0 && __builtin_mul_overflow(dim0, dim1, &physicalRows);
    OP_CHECK_IF(rowsOverflow,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "expanded_x",
                                                      Ops::Base::ToString(expandedX).c_str(),
                                                      (std::string(typeName) + " expanded_x E*C overflow.").c_str()),
                return ge::GRAPH_FAILED);
    rows = (dim0 < 0 || dim1 < 0) ? UNKNOWN_DIM_VALUE_ : physicalRows;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferMx4Shape(const gert::InferShapeContext* context, const gert::Shape& expandedX, int64_t h,
                                     int64_t k, int64_t indexCount, gert::Shape* output)
{
    const auto scale = context->GetOptionalInputShape(INDEX_IN_EXPANDED_X_SCALE);
    OP_CHECK_IF(scale == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "expanded_x_scale"),
                return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    OP_CHECK_IF(k <= 0 || indexCount < UNKNOWN_DIM_VALUE_ || (indexCount >= 0 && indexCount % k != 0) ||
                    (h != UNKNOWN_DIM_VALUE_ && (h <= 0 || h % 2 != 0)),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "expanded_x, expanded_row_idx, k",
                                                         "Invalid MXFP4 width, index count or top-K."),
                return ge::GRAPH_FAILED);
    int64_t rows = UNKNOWN_DIM_VALUE_;
    if (!IsUnknownRank(&expandedX)) {
        rows = expandedX.GetDim(0);
        const int64_t cols = expandedX.GetDimNum() == SHAPE_SIZE + 1 ? expandedX.GetDim(1) : 1;
        OP_CHECK_IF(rows < UNKNOWN_DIM_VALUE_ || cols < UNKNOWN_DIM_VALUE_ ||
                        (rows >= 0 && cols >= 0 && __builtin_mul_overflow(rows, cols, &rows)) ||
                        (cols >= 0 && rows == 0 && indexCount > 0),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "expanded_x",
                                                          Ops::Base::ToString(expandedX).c_str(),
                                                          "Invalid MXFP4 physical row count."),
                    return ge::GRAPH_FAILED);
        if (cols == UNKNOWN_DIM_VALUE_) {
            rows = UNKNOWN_DIM_VALUE_;
        }
    }
    if (!IsUnknownRank(scale)) {
        const int64_t blocks = h == UNKNOWN_DIM_VALUE_ ? h : Ops::Base::CeilDiv(h, MXFP4_BLOCK_SIZE);
        OP_CHECK_IF(scale->GetDimNum() != SHAPE_SIZE + 1 || !IsValidShape(scale->GetDim(0), rows) ||
                        !IsValidShape(scale->GetDim(1), blocks) || !IsValidShape(scale->GetDim(2), SHAPE_SIZE) ||
                        scale->GetDim(0) < UNKNOWN_DIM_VALUE_ || scale->GetDim(1) < UNKNOWN_DIM_VALUE_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "expanded_x_scale",
                                                          Ops::Base::ToString(*scale).c_str(),
                                                          "Expected shape (R, ceil(H/64), 2)."),
                    return ge::GRAPH_FAILED);
    }
    *output = {indexCount == UNKNOWN_DIM_VALUE_ ? indexCount : indexCount / k, h};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferMx8Shape(const gert::InferShapeContext* context, const gert::Shape& expandedX, int64_t h,
                                     int64_t k, int64_t indexCount, gert::Shape* output)
{
    const auto scale = context->GetOptionalInputShape(INDEX_IN_EXPANDED_X_SCALE);
    OP_CHECK_IF(scale == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "expanded_x_scale"),
                return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    // MXFP8 不做 H%32 硬校验（设计确认）：kernel 按补齐范式处理任意 H（见 IsHFullLoad），
    // 尾块不足 32 元素时单独占一个 scale；保持动态维 -1 放行。
    OP_CHECK_IF(k <= 0 || indexCount < UNKNOWN_DIM_VALUE_ || (indexCount >= 0 && indexCount % k != 0) ||
                    (h != UNKNOWN_DIM_VALUE_ && h <= 0),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "expanded_x, expanded_row_idx, k",
                                                         "Invalid MXFP8 width, index count or top-K."),
                return ge::GRAPH_FAILED);
    // scale 与 expanded_x 同物理行，见 GetDequantPhysicalRows。rows==0 且 indexCount>0 时拒绝
    // （空输入仅在索引也为空时合法）
    int64_t rows = UNKNOWN_DIM_VALUE_;
    ge::graphStatus ret = GetDequantPhysicalRows(context, expandedX, "MXFP8", rows);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    OP_CHECK_IF(rows == 0 && indexCount > 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "expanded_x",
                                                      Ops::Base::ToString(expandedX).c_str(),
                                                      "MXFP8 expanded_x has 0 rows but non-empty index."),
                return ge::GRAPH_FAILED);
    if (!IsUnknownRank(scale)) {
        const int64_t blocks =
            h == UNKNOWN_DIM_VALUE_ ? UNKNOWN_DIM_VALUE_ : (h + MXFP8_SCALE_BLOCK_SIZE - 1) / MXFP8_SCALE_BLOCK_SIZE;
        const int64_t stride = blocks == UNKNOWN_DIM_VALUE_ ?
                                   UNKNOWN_DIM_VALUE_ :
                                   (blocks + MXFP8_SCALE_ALIGN - 1) / MXFP8_SCALE_ALIGN * MXFP8_SCALE_ALIGN;
        OP_CHECK_IF(scale->GetDimNum() != SHAPE_SIZE || !IsValidShape(scale->GetDim(0), rows) ||
                        !IsValidShape(scale->GetDim(1), stride) || scale->GetDim(0) < UNKNOWN_DIM_VALUE_ ||
                        scale->GetDim(1) < UNKNOWN_DIM_VALUE_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "expanded_x_scale", Ops::Base::ToString(*scale).c_str(),
                        "Expected shape (R, CeilAlign(CeilDiv(H, 32), 2)), where R is "
                        "the physical row count of expanded_x (E*C in drop/pad mode)."),
                    return ge::GRAPH_FAILED);
    }
    *output = {indexCount == UNKNOWN_DIM_VALUE_ ? indexCount : indexCount / k, h};
    return ge::GRAPH_SUCCESS;
}

// HIFLOAT4：反量化 scale 与 expanded_x 按物理行对齐，形状为 (R, H / 64)；K 由 CheckOptionalShapesAndK
// 按通用规则解析后传入（scales 存在时取其第二维，否则取属性 k）。
static ge::graphStatus InferHif4Shape(const gert::InferShapeContext* context, const gert::Shape& expandedX, int64_t h,
                                      int64_t k, int64_t indexCount, gert::Shape* output)
{
    const auto scale = context->GetOptionalInputShape(INDEX_IN_EXPANDED_X_SCALE);
    OP_CHECK_IF(scale == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "expanded_x_scale"),
                return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    OP_CHECK_IF(k <= 0 || indexCount < UNKNOWN_DIM_VALUE_ || (indexCount >= 0 && indexCount % k != 0) ||
                    (h != UNKNOWN_DIM_VALUE_ && (h <= 0 || h % HIF4_BLOCK_SIZE != 0)),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "expanded_x, expanded_row_idx, k",
                                                         "Invalid HIFLOAT4 width, index count or top-K."),
                return ge::GRAPH_FAILED);
    // 物理行数的口径见 GetDequantPhysicalRows
    int64_t rows = UNKNOWN_DIM_VALUE_;
    ge::graphStatus ret = GetDequantPhysicalRows(context, expandedX, "HIFLOAT4", rows);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    OP_CHECK_IF(indexCount == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "expanded_row_idx", std::to_string(indexCount),
                    "HIFLOAT4 requires a non-empty expanded_row_idx because NUM_ROWS must be greater than 0."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rows == 0 && indexCount > 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "expanded_x",
                                                      Ops::Base::ToString(expandedX).c_str(),
                                                      "HIFLOAT4 expanded_x has 0 rows but non-empty index."),
                return ge::GRAPH_FAILED);
    if (!IsUnknownRank(scale)) {
        const int64_t blocks = h == UNKNOWN_DIM_VALUE_ ? UNKNOWN_DIM_VALUE_ : h / HIF4_BLOCK_SIZE;
        OP_CHECK_IF(scale->GetDimNum() != SHAPE_SIZE || !IsValidShape(scale->GetDim(0), rows) ||
                        !IsValidShape(scale->GetDim(1), blocks) || scale->GetDim(0) < UNKNOWN_DIM_VALUE_ ||
                        scale->GetDim(1) < UNKNOWN_DIM_VALUE_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "expanded_x_scale", Ops::Base::ToString(*scale).c_str(),
                        "Expected shape (R, H / 64), where R is the physical row count of expanded_x "
                        "(E*C in drop/pad mode) and H is a multiple of 64."),
                    return ge::GRAPH_FAILED);
    }
    *output = {indexCount == UNKNOWN_DIM_VALUE_ ? indexCount : indexCount / k, h};
    return ge::GRAPH_SUCCESS;
}

// 量化输入（MXFP4 / MXFP8 / HIFLOAT4）的形状推导：先按 NUM_ROWS = 索引长度 / K 校验辅助输入的形状，再按输入
// 类型推导输出的形状。K 不合法时不检查辅助输入，交给格式检查函数报错。
static ge::graphStatus InferQuantizedShape(const gert::InferShapeContext* context, DataType expandedXDtype,
                                           const gert::Shape& expandedX, int64_t h, int64_t k, int64_t indexCount,
                                           const gert::Shape* skip1InputShape, const gert::Shape* skip2InputShape,
                                           const gert::Shape* biasInputShape, const gert::Shape* scalesInputShape,
                                           const gert::Shape* expertIdxShape, gert::Shape* output)
{
    if (k > 0) {
        const int64_t numRows = indexCount >= 0 ? indexCount / k : UNKNOWN_DIM_VALUE_;
        if (CheckQuantizedAuxShapes(context, numRows, k, h, skip1InputShape, skip2InputShape, biasInputShape,
                                    scalesInputShape, expertIdxShape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    if (expandedXDtype == ge::DT_FLOAT4_E2M1) {
        return InferMx4Shape(context, expandedX, h, k, indexCount, output);
    }
    if (IsMx8Type(expandedXDtype)) {
        return InferMx8Shape(context, expandedX, h, k, indexCount, output);
    }
    return InferHif4Shape(context, expandedX, h, k, indexCount, output);
}

static ge::graphStatus GetDropPadModeAndOutShape(gert::InferShapeContext* context, int64_t& dropPadMode,
                                                 gert::Shape*& outShape)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "attrs",
                    "Required attrs metadata is null; context->GetAttrs() must provide a valid object."),
                return ge::GRAPH_FAILED);
    const int64_t* dropPadModePtr = attrs->GetAttrPointer<int64_t>(ATTR_DROP_PAD_MODE);
    OP_CHECK_IF(dropPadModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "drop_pad_mode"),
                return ge::GRAPH_FAILED);
    dropPadMode = *dropPadModePtr;

    outShape = context->GetOutputShape(INDEX_OUT);
    OP_CHECK_IF(dropPadMode < VALUE_MODE_0 || dropPadMode > VALUE_MODE_3,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "drop_pad_mode",
                                                      std::to_string(dropPadMode).c_str(), "must be in [0, 3]"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckExpandedShapes(gert::InferShapeContext* context, int64_t dropPadMode, gert::Shape* outShape,
                                           const gert::Shape*& expandedXShape, int64_t& lastDimExpandedX,
                                           const gert::Shape*& expandedRowIdxShape, bool& earlyReturn, bool isQuantized)
{
    ge::graphStatus ret = CheckExpandedXShape(context, dropPadMode, outShape, &expandedXShape, &lastDimExpandedX,
                                              earlyReturn, isQuantized);
    if (ret != ge::GRAPH_SUCCESS || earlyReturn) {
        return ret;
    }

    ret = CheckExpandedRowIdxShape(context, outShape, &expandedRowIdxShape, earlyReturn, isQuantized);
    if (ret != ge::GRAPH_SUCCESS || earlyReturn) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOptionalShapesAndK(gert::InferShapeContext* context, gert::Shape* outShape,
                                               const gert::Shape*& skip1InputShape, const gert::Shape*& skip2InputShape,
                                               const gert::Shape*& biasInputShape, const gert::Shape*& scalesInputShape,
                                               const gert::Shape*& expertIdxShape, int64_t& k, bool& earlyReturn)
{
    const std::pair<size_t, const char*> optional2D[] = {{INDEX_IN_SKIP1, "skip1"},
                                                         {INDEX_IN_SKIP2, "skip2"},
                                                         {INDEX_IN_BIAS, "bias"},
                                                         {INDEX_IN_SCALES, "scales"},
                                                         {INDEX_IN_EXPERT_IDX, "expert_idx"}};
    const gert::Shape* shapes[OPTIONAL_2D_INPUT_NUM] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    for (size_t i = 0; i < OPTIONAL_2D_INPUT_NUM; ++i) {
        ge::graphStatus ret = CheckOptionalInputShape(context, optional2D[i].first, optional2D[i].second, outShape,
                                                      &shapes[i], earlyReturn);
        if (ret != ge::GRAPH_SUCCESS || earlyReturn) {
            return ret;
        }
    }
    skip1InputShape = shapes[0];
    skip2InputShape = shapes[1];
    biasInputShape = shapes[2];
    scalesInputShape = shapes[3];
    expertIdxShape = shapes[4];

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs"), return ge::GRAPH_FAILED);
    const int64_t* kPtr = attrs->GetAttrPointer<int64_t>(ATTR_K);
    OP_CHECK_IF(kPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "k"), return ge::GRAPH_FAILED);
    k = *kPtr;
    if (scalesInputShape != nullptr && !IsUnknownRank(scalesInputShape)) {
        int64_t scalesDim1 = scalesInputShape->GetDim(1);
        // k > 1 means user explicitly specified k, need to verify consistency with scales dim1
        if (*kPtr > 1) {
            OP_CHECK_IF(scalesDim1 != UNKNOWN_DIM_VALUE_ && *kPtr != scalesDim1,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            context->GetNodeName(), "k", std::to_string(*kPtr).c_str(), "k must equal scales dim1"),
                        return ge::GRAPH_FAILED);
        }
        k = scalesDim1;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Infershape4MoeFinalizeRoutingV2(gert::InferShapeContext* context)
{
    int64_t dropPadMode = 0;
    gert::Shape* outShape = nullptr;
    if (GetDropPadModeAndOutShape(context, dropPadMode, outShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto desc = context->GetInputDesc(INDEX_IN_EXPANDED_X);
    const DataType expandedXDtype = desc != nullptr ? desc->GetDataType() : ge::DT_UNDEFINED;
    const bool isMx4 = expandedXDtype == ge::DT_FLOAT4_E2M1;
    const bool isMx8 = IsMx8Type(expandedXDtype);
    const bool isHif4 = expandedXDtype == Ops::Transformer::DT_HIFLOAT4;
    const bool isQuantized = isMx4 || isMx8 || isHif4; // 反量化 scale 与 expanded_x 按物理行对齐的量化输入

    const gert::Shape* expandedXShape = nullptr;
    const gert::Shape* expandedRowIdxShape = nullptr;
    const gert::Shape* skip1InputShape = nullptr;
    const gert::Shape* skip2InputShape = nullptr;
    const gert::Shape* biasInputShape = nullptr;
    const gert::Shape* scalesInputShape = nullptr;
    const gert::Shape* expertIdxShape = nullptr;
    int64_t lastDimExpandedX = -1;
    int64_t k = 0;
    bool earlyReturn = false;
    ge::graphStatus ret = CheckExpandedShapes(context, dropPadMode, outShape, expandedXShape, lastDimExpandedX,
                                              expandedRowIdxShape, earlyReturn, isQuantized);
    if (ret != ge::GRAPH_SUCCESS || earlyReturn) {
        return ret;
    }

    ret = CheckOptionalShapesAndK(context, outShape, skip1InputShape, skip2InputShape, biasInputShape, scalesInputShape,
                                  expertIdxShape, k, earlyReturn);
    if (ret != ge::GRAPH_SUCCESS || earlyReturn) {
        return ret;
    }

    // 索引长度只在这里解析一次；rank 未知时为未知（-1）
    const int64_t indexCount = IsUnknownRank(expandedRowIdxShape) ? UNKNOWN_DIM_VALUE_ : expandedRowIdxShape->GetDim(0);

    if (isQuantized) {
        return InferQuantizedShape(context, expandedXDtype, *expandedXShape, lastDimExpandedX, k, indexCount,
                                   skip1InputShape, skip2InputShape, biasInputShape, scalesInputShape, expertIdxShape,
                                   outShape);
    }

    // 各项检查已经打印了具体的报错原因，这里不再重复打印
    if (CheckCrossInputConsistency(context, dropPadMode, lastDimExpandedX, expandedXShape, expandedRowIdxShape,
                                   skip1InputShape, skip2InputShape, biasInputShape, scalesInputShape,
                                   expertIdxShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return MoeCopyShapeInput2OutputWithIdx(context, k);
}

IMPL_OP_INFERSHAPE(MoeFinalizeRoutingV2).InferShape(Infershape4MoeFinalizeRoutingV2);
} // namespace ops
