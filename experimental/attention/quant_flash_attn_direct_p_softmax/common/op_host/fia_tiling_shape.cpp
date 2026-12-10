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
 * \file fia_tiling_shape.cpp
 * \brief
 */

#include <vector>
#include <algorithm>
#include "fia_tiling_shape.h"

namespace optiling {
static const std::map<DirectPSoftmaxLayout, std::vector<DirectPSoftmaxAxis>> FIA_LAYOUT_AXIS_MAP = {
    {DirectPSoftmaxLayout::BSH, {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::S, DirectPSoftmaxAxis::H}},
    {DirectPSoftmaxLayout::BSND,
     {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::S, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::BNSD,
     {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::S, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::NZ,
     {DirectPSoftmaxAxis::Bn, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::D1, DirectPSoftmaxAxis::Bs,
      DirectPSoftmaxAxis::D0}},
    {DirectPSoftmaxLayout::TND, {DirectPSoftmaxAxis::T, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::NBSD,
     {DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::S, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::NTD, {DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::T, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::BS2, {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::S1S2, {DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::BnBsH, {DirectPSoftmaxAxis::Bn, DirectPSoftmaxAxis::Bs, DirectPSoftmaxAxis::H}},
    {DirectPSoftmaxLayout::BnNBsD,
     {DirectPSoftmaxAxis::Bn, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::Bs, DirectPSoftmaxAxis::D}},
    {DirectPSoftmaxLayout::BNS1S2,
     {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::INS1S2,
     {DirectPSoftmaxAxis::CONST, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::BNS11,
     {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::CONST}},
    {DirectPSoftmaxLayout::TN1, {DirectPSoftmaxAxis::T, DirectPSoftmaxAxis::N, DirectPSoftmaxAxis::CONST}},
    {DirectPSoftmaxLayout::BS1S2, {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::B1S1S2,
     {DirectPSoftmaxAxis::B, DirectPSoftmaxAxis::CONST, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::IS1S2, {DirectPSoftmaxAxis::CONST, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::I1S1S2,
     {DirectPSoftmaxAxis::CONST, DirectPSoftmaxAxis::CONST, DirectPSoftmaxAxis::S1, DirectPSoftmaxAxis::S2}},
    {DirectPSoftmaxLayout::S1S1, {DirectPSoftmaxAxis::S1}},
};

static bool equal_to(const int64_t& a, const int64_t& b)
{
    return (a == b);
}

static bool greater(const int64_t& a, const int64_t& b)
{
    return (a > b);
}

static bool greater_equal(const int64_t& a, const int64_t& b)
{
    return (a >= b);
}

static bool less(const int64_t& a, const int64_t& b)
{
    return (a < b);
}

static bool less_equal(const int64_t& a, const int64_t& b)
{
    return (a <= b);
}

static bool not_equal_to(const int64_t& a, const int64_t& b)
{
    return (a != b);
}

static bool ignore_input(const int64_t& a, const int64_t& b)
{
    (void)a;
    (void)b;
    return true;
}

static ge::graphStatus GetLayoutAxes(std::vector<DirectPSoftmaxAxis>& layoutAxes, const DirectPSoftmaxLayout& layout,
                                     const std::string& opName, const std::string& funcName)
{
    auto it = FIA_LAYOUT_AXIS_MAP.find(layout);
    if (it == FIA_LAYOUT_AXIS_MAP.end()) {
        OP_LOGE(opName, "[%s] compare layout %s is unsupported.", funcName.c_str(),
                DirectPSoftmaxLayoutToSerialString(layout).c_str());
        return ge::GRAPH_FAILED;
    }
    layoutAxes = it->second;
    return ge::GRAPH_SUCCESS;
}

const std::map<DirectPSoftmaxCompareType, DirectPSoftmaxCompareFunc<int64_t>>
    DirectPSoftmaxTilingShapeCompare::compareFuncMap_ = {{DirectPSoftmaxCompareType::EQUAL, equal_to},
                                                         {DirectPSoftmaxCompareType::GREATER, greater},
                                                         {DirectPSoftmaxCompareType::GREATER_EQUAL, greater_equal},
                                                         {DirectPSoftmaxCompareType::LESS, less},
                                                         {DirectPSoftmaxCompareType::LESS_EQUAL, less_equal},
                                                         {DirectPSoftmaxCompareType::NOT_EQUAL, not_equal_to},
                                                         {DirectPSoftmaxCompareType::IGNORE_INPUT, ignore_input}

};

std::string DirectPSoftmaxLayoutToSerialString(DirectPSoftmaxLayout layout)
{
    const std::map<DirectPSoftmaxLayout, std::string> layout2Str = {
        {DirectPSoftmaxLayout::BSH, "BSH"},       {DirectPSoftmaxLayout::BSND, "BSND"},
        {DirectPSoftmaxLayout::BNSD, "BNSD"},     {DirectPSoftmaxLayout::NZ, "NZ"},
        {DirectPSoftmaxLayout::TND, "TND"},       {DirectPSoftmaxLayout::NBSD, "NBSD"},
        {DirectPSoftmaxLayout::NTD, "NTD"},       {DirectPSoftmaxLayout::S1S2, "S1S2"},
        {DirectPSoftmaxLayout::BS2, "BS2"},       {DirectPSoftmaxLayout::BnBsH, "BnBsH"},
        {DirectPSoftmaxLayout::BnNBsD, "BnNBsD"}, {DirectPSoftmaxLayout::BNS1S2, "BNS1S2"},
        {DirectPSoftmaxLayout::INS1S2, "1NS1S2"}, {DirectPSoftmaxLayout::BNS11, "BNS11"},
        {DirectPSoftmaxLayout::TN1, "TN1"},       {DirectPSoftmaxLayout::BS1S2, "BS1S2"},
        {DirectPSoftmaxLayout::B1S1S2, "B1S1S2"}, {DirectPSoftmaxLayout::IS1S2, "1S1S2"},
        {DirectPSoftmaxLayout::I1S1S2, "11S1S2"}};

    if (layout2Str.find(layout) != layout2Str.end()) {
        return layout2Str.at(layout);
    }
    return "UNKNOWN";
}

static const std::string AXIS_SERIAL_STRINGS[] = {"B",  "S",  "N",  "D",  "H",  "T",    "D1",
                                                  "D0", "S1", "S2", "Bn", "Bs", "CONST"};

std::string DirectPSoftmaxAxisToSerialString(DirectPSoftmaxAxis axis)
{
    uint32_t idx = static_cast<uint32_t>(axis);
    return (idx < sizeof(AXIS_SERIAL_STRINGS) / sizeof(AXIS_SERIAL_STRINGS[0])) ? AXIS_SERIAL_STRINGS[idx] : "UNKNOWN";
}

bool DirectPSoftmaxTilingShape::HasAxis(const DirectPSoftmaxAxis& axis) const
{
    const auto& layoutIt = FIA_LAYOUT_AXIS_MAP.find(layout_);
    if (layoutIt == FIA_LAYOUT_AXIS_MAP.end()) {
        return false;
    }

    const std::vector<DirectPSoftmaxAxis>& axes = layoutIt->second;
    const auto& axisIt = std::find(axes.begin(), axes.end(), axis);
    if (axisIt == axes.end()) {
        return false;
    }

    return true;
}

size_t DirectPSoftmaxTilingShape::GetAxisIdx(const DirectPSoftmaxAxis& axis) const
{
    if (HasAxis(axis)) {
        const std::vector<DirectPSoftmaxAxis>& axes = FIA_LAYOUT_AXIS_MAP.find(layout_)->second;
        const auto& axisIt = std::find(axes.begin(), axes.end(), axis);
        return std::distance(axes.begin(), axisIt);
    }
    return 0;
}

int64_t DirectPSoftmaxTilingShape::GetAxisNum(const DirectPSoftmaxAxis& axis) const
{
    return HasAxis(axis) ? shape_.GetDim(GetAxisIdx(axis)) : invalidDimValue_;
}

ge::graphStatus DirectPSoftmaxTilingShape::CheckHasAxis(const DirectPSoftmaxAxis& axis,
                                                        const std::string& funcName) const
{
    if (shape_.GetDimNum() == 0) {
        std::string reason = "[" + funcName + "] The shape dim of " + name_ + " cannot be 0";
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_, name_.c_str(), std::to_string(0).c_str(), reason.c_str());
        return ge::GRAPH_FAILED;
    }

    std::vector<DirectPSoftmaxAxis> layoutAxes;
    if (GetLayoutAxes(layoutAxes, layout_, opName_, funcName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (shape_.GetDimNum() != layoutAxes.size()) {
        std::string dimStr = std::to_string(shape_.GetDimNum());
        std::string reason = "[" + funcName + "] The shape dim of " + name_ +
                             " must be equal to the axes size of layout(" +
                             DirectPSoftmaxLayoutToSerialString(layout_) + "): " + std::to_string(layoutAxes.size());
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_, name_.c_str(), dimStr.c_str(), reason.c_str());
        return ge::GRAPH_FAILED;
    }

    if ((axis == DirectPSoftmaxAxis::D)) {
        if (HasShapeD()) {
            return ge::GRAPH_SUCCESS;
        } else if (!HasShapeH()) {
            OP_LOGE(opName_, "[%s] %s's layout is %s, do not have D and H.", funcName.c_str(), name_.c_str(),
                    DirectPSoftmaxLayoutToSerialString(layout_).c_str());
            return ge::GRAPH_FAILED;
        } else if (!hasSetN_) {
            OP_LOGE(opName_, "[%s] %s's N is not specified, cannot caculate D by H.", funcName.c_str(), name_.c_str());
            return ge::GRAPH_FAILED;
        } else if (N_ == 0) {
            OP_LOGE(opName_, "[%s] %s's N is 0.", funcName.c_str(), name_.c_str());
            return ge::GRAPH_FAILED;
        } else if (GetShapeH() % N_ != 0) {
            OP_LOGE(opName_, "[%s] %s's H(%ld) should be an integer multiple of N(%ld).", funcName.c_str(),
                    name_.c_str(), GetShapeH(), N_);
            return ge::GRAPH_FAILED;
        }
    } else if (HasAxis(axis)) {
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE(opName_, "[%s] %s's layout is %s, %s is not exists.", funcName.c_str(), name_.c_str(),
            DirectPSoftmaxLayoutToSerialString(layout_).c_str(), DirectPSoftmaxAxisToSerialString(axis).c_str());
    return ge::GRAPH_FAILED;
}

std::string DirectPSoftmaxTilingShapeCompare::CompareTypeToSerialString(
    const DirectPSoftmaxCompareType compareType) const
{
    switch (compareType) {
        case DirectPSoftmaxCompareType::EQUAL:
            return "EQUAL";
        case DirectPSoftmaxCompareType::GREATER:
            return "GREATER";
        case DirectPSoftmaxCompareType::GREATER_EQUAL:
            return "GREATER_EQUAL";
        case DirectPSoftmaxCompareType::LESS:
            return "LESS";
        case DirectPSoftmaxCompareType::LESS_EQUAL:
            return "LESS_EQUAL";
        case DirectPSoftmaxCompareType::NOT_EQUAL:
            return "NOT_EQUAL";
        default:
            return "UNKNOWN";
    }
}

std::string DirectPSoftmaxTilingShapeCompare::CompareTypeToSerialSymbolString(
    const DirectPSoftmaxCompareType& compareType) const
{
    switch (compareType) {
        case DirectPSoftmaxCompareType::EQUAL:
            return "==";
        case DirectPSoftmaxCompareType::GREATER:
            return ">";
        case DirectPSoftmaxCompareType::GREATER_EQUAL:
            return ">=";
        case DirectPSoftmaxCompareType::LESS:
            return "<";
        case DirectPSoftmaxCompareType::LESS_EQUAL:
            return "<=";
        case DirectPSoftmaxCompareType::NOT_EQUAL:
            return "!=";
        default:
            return "UNKNOWN";
    }
}

ge::graphStatus DirectPSoftmaxTilingShapeCompare::GetExpectedShapeSpecial(
    gert::Shape& shapeExpected, const DirectPSoftmaxTilingShapeCompareParam& param, const std::string& funcName) const
{
    if (layout_ == DirectPSoftmaxLayout::BNS1S2) {
        shapeExpected = gert::Shape({param.B, param.N, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::INS1S2) {
        shapeExpected = gert::Shape({param.CONST, param.N, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::BNS11) {
        shapeExpected = gert::Shape({param.B, param.N, param.S1, param.CONST});
    } else if (layout_ == DirectPSoftmaxLayout::TN1) {
        shapeExpected = gert::Shape({param.T, param.N, param.CONST});
    } else if (layout_ == DirectPSoftmaxLayout::BS2) {
        shapeExpected = gert::Shape({param.B, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::S1S2) {
        shapeExpected = gert::Shape({param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::BS1S2) {
        shapeExpected = gert::Shape({param.B, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::B1S1S2) {
        shapeExpected = gert::Shape({param.B, param.CONST, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::IS1S2) {
        shapeExpected = gert::Shape({param.CONST, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::I1S1S2) {
        shapeExpected = gert::Shape({param.CONST, param.CONST, param.S1, param.S2});
    } else if (layout_ == DirectPSoftmaxLayout::S1S1) {
        shapeExpected = gert::Shape({param.S1});
    } else {
        OP_LOGE(opName_, "[%s] layout %s is unsupported", funcName.c_str(),
                DirectPSoftmaxLayoutToSerialString(layout_).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DirectPSoftmaxTilingShapeCompare::GetExpectedShape(gert::Shape& shapeExpected,
                                                                   const DirectPSoftmaxTilingShapeCompareParam& param,
                                                                   const std::string& funcName) const
{
    if (layout_ == DirectPSoftmaxLayout::BSH) {
        shapeExpected = gert::Shape({param.B, param.S, param.H});
    } else if (layout_ == DirectPSoftmaxLayout::BSND) {
        shapeExpected = gert::Shape({param.B, param.S, param.N, param.D});
    } else if (layout_ == DirectPSoftmaxLayout::BNSD) {
        shapeExpected = gert::Shape({param.B, param.N, param.S, param.D});
    } else if (layout_ == DirectPSoftmaxLayout::BnBsH) {
        shapeExpected = gert::Shape({param.Bn, param.Bs, param.H});
    } else if (layout_ == DirectPSoftmaxLayout::BnNBsD) {
        shapeExpected = gert::Shape({param.Bn, param.N, param.Bs, param.D});
    } else if (layout_ == DirectPSoftmaxLayout::NZ) {
        shapeExpected = gert::Shape({param.Bn, param.N, param.D / param.D0, param.Bs, param.D0});
    } else if (layout_ == DirectPSoftmaxLayout::TND) {
        shapeExpected = gert::Shape({param.T, param.N, param.D});
    } else if (layout_ == DirectPSoftmaxLayout::NBSD) {
        shapeExpected = gert::Shape({param.N, param.B, param.S, param.D});
    } else if (layout_ == DirectPSoftmaxLayout::NTD) {
        shapeExpected = gert::Shape({param.N, param.T, param.D});
    } else {
        return GetExpectedShapeSpecial(shapeExpected, param, funcName);
    }
    return ge::GRAPH_SUCCESS;
}

DirectPSoftmaxCompareType DirectPSoftmaxTilingShapeCompare::GetCompareType(
    const std::map<DirectPSoftmaxAxis, DirectPSoftmaxCompareType>& compareTypeMap, const DirectPSoftmaxAxis& axis) const
{
    auto it = compareTypeMap.find(axis);
    auto compareType = DirectPSoftmaxCompareType::EQUAL;
    if (it != compareTypeMap.end()) {
        compareType = it->second;
    }
    return compareType;
}

ge::graphStatus DirectPSoftmaxTilingShapeCompare::GetCompareFunc(const DirectPSoftmaxCompareType& compareType,
                                                                 DirectPSoftmaxCompareFunc<int64_t>& compareFunc,
                                                                 const std::string& funcName) const
{
    auto it = compareFuncMap_.find(compareType);
    if (it == compareFuncMap_.end()) {
        OP_LOGE(opName_, "[%s] compare type %s is unsupported.", funcName.c_str(),
                CompareTypeToSerialString(compareType).c_str());
        return ge::GRAPH_FAILED;
    }
    compareFunc = it->second;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DirectPSoftmaxTilingShapeCompare::CompareShape(DirectPSoftmaxTilingShapeCompareParam& param,
                                                               const std::string& funcName) const
{
    param.H = param.N * param.D;
    gert::Shape shapeExpected;
    if (GetExpectedShape(shapeExpected, param, funcName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    std::vector<DirectPSoftmaxAxis> layoutAxes;
    if (GetLayoutAxes(layoutAxes, layout_, opName_, funcName) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if ((shape_.GetDimNum() != shapeExpected.GetDimNum()) || (shape_.GetDimNum() != layoutAxes.size())) {
        OP_LOGE(opName_,
                "[%s] %s shape dimension is %zu, expected shape dimension is %zu, layout(%s) axes size is %zu, they "
                "should be equal.",
                funcName.c_str(), name_.c_str(), shape_.GetDimNum(), shapeExpected.GetDimNum(),
                DirectPSoftmaxLayoutToSerialString(layout_).c_str(), layoutAxes.size());
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < shape_.GetDimNum(); i++) {
        auto axis = layoutAxes[i];
        auto compareType = GetCompareType(param.compareTypeMap, axis);
        DirectPSoftmaxCompareFunc<int64_t> compareFunc;
        if (GetCompareFunc(compareType, compareFunc, funcName) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        if (!compareFunc(shape_.GetDim(i), shapeExpected.GetDim(i))) {
            if (param.compareTypeMap.empty()) {
                OP_LOGE(opName_, "[%s] %s layout is %s, shape %s should be equal to %s.", funcName.c_str(),
                        name_.c_str(), DirectPSoftmaxLayoutToSerialString(layout_).c_str(), GetShapeStr(shape_).c_str(),
                        GetShapeStr(shapeExpected).c_str());
            } else {
                OP_LOGE(
                    opName_,
                    "[%s] %s layout is %s, shape is %s, expected shape is %s, axis %s(%ld) should be %s expected %ld.",
                    funcName.c_str(), name_.c_str(), DirectPSoftmaxLayoutToSerialString(layout_).c_str(),
                    GetShapeStr(shape_).c_str(), GetShapeStr(shapeExpected).c_str(),
                    DirectPSoftmaxAxisToSerialString(axis).c_str(), shape_.GetDim(i),
                    CompareTypeToSerialSymbolString(compareType).c_str(), shapeExpected.GetDim(i));
            }
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
