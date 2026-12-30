/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_v2_kgroup_tiling.cpp
 * \brief K-group tiling implementation for DAV_3510 A8W4 WeightNZ grouped matmul SwiGLU quant v2.
 */

#include "grouped_matmul_swiglu_quant_v2_kgroup_tiling.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include "securec.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tiling_key.h"
#include "../grouped_matmul_swiglu_quant_v2_tiling.h"

namespace optiling {
namespace {
using namespace GroupedMatmulSwigluQuantV2Tiling;

constexpr uint64_t KGROUP_BASE_M = 128UL;
constexpr uint64_t KGROUP_BASE_H = 128UL;
static_assert(KGROUP_BASE_H > 0 && KGROUP_BASE_H % 32 == 0,
              "The SwiGLU branch tile width must be a positive multiple of 32.");
constexpr uint64_t KGROUP_BASE_K = 256UL;
constexpr uint64_t KGROUP_L1_K_ALIGN = 32UL;
constexpr uint64_t KGROUP_L1_K_SMALL = 128UL;
constexpr uint64_t KGROUP_L1_K_MEDIUM = 256UL;
constexpr uint64_t KGROUP_L1_K_LARGE = 512UL;
constexpr uint64_t KGROUP_PER_CHANNEL_L1_K = 1024UL;
constexpr uint64_t KGROUP_STAGE1_PLANE_COUNT = 6UL;
constexpr uint64_t KGROUP_FP32_BLOCK_ELEMS = 8UL;
constexpr uint64_t KGROUP_QUANT_SLOT_COUNT = 2UL;
constexpr uint64_t KGROUP_VECTOR_BYTES = 256UL;
constexpr uint64_t KGROUP_VECTOR_FLOATS = KGROUP_VECTOR_BYTES / sizeof(float);
constexpr uint64_t KGROUP_MAX_COPY_BLOCKS = 4095UL;
constexpr uint64_t KGROUP_MAX_COPY_BYTES = 2097151UL;
constexpr int64_t MIN_K_SIZE = 16;
constexpr int64_t MAX_K_SIZE = 20000;
constexpr int64_t K_ALIGN = 16;
constexpr int64_t MIN_N_SIZE = 64;
constexpr int64_t MAX_N_SIZE = 10240;
constexpr int64_t N_ALIGN = 64;
constexpr int64_t MAX_EXPERT_NUM = 1024;
constexpr size_t WEIGHT_NZ_SINGLE_RANK = 5U;
constexpr size_t WEIGHT_NZ_MULTI_RANK = 4U;

template <typename T>
constexpr T CeilAlign(T value, T align)
{
    if (align == 0 || value == 0) {
        return value;
    }
    return ((value - 1) / align + 1) * align;
}

template <typename T>
constexpr T FloorAlign(T value, T align)
{
    return align == 0 ? value : (value / align) * align;
}

inline ge::Format GetPrimaryStorageFormat(const gert::CompileTimeTensorDesc* desc)
{
    return static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetFormat().GetStorageFormat()));
}

inline bool IsPlainFormat(ge::Format format)
{
    return format == ge::FORMAT_ND || format == ge::FORMAT_NCL || format == ge::FORMAT_NCHW;
}
std::string ShapeToLogString(const gert::Shape& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        result += (i == 0U ? "" : ",") + std::to_string(shape.GetDim(i));
    }
    return result + "]";
}
} // namespace

void GroupedMatmulSwigluQuantV2KGroupTiling::Reset()
{
    data_ = {};
    aicoreParams_ = {};
    aivNum_ = 0U;
    npuArch_ = NpuArch::DAV_3510;
    numBlocks_ = 0U;
    workspaceSize_ = 0UL;
    tilingKey_ = 0UL;
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::GetPlatformInfo()
{
    OP_CHECK_IF(context_ == nullptr,
                OP_LOGE_FOR_INVALID_VALUE("GroupedMatmulSwigluQuantV2", "context", "nullptr", "not nullptr"),
                return ge::GRAPH_FAILED);
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        const auto* compileInfo = context_->GetCompileInfo<GMMSwigluV2CompileInfo>();
        OP_CHECK_IF(compileInfo == nullptr,
                    OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "compileInfo", "nullptr",
                                              "not nullptr when platformInfo is nullptr"),
                    return ge::GRAPH_FAILED);
        aicoreParams_.aicNum = compileInfo->aicNum_;
        aivNum_ = compileInfo->aivNum_;
        aicoreParams_.ubSize = compileInfo->ubSize_;
        aicoreParams_.l1Size = compileInfo->l1Size_;
        aicoreParams_.l0aSize = compileInfo->l0ASize_;
        aicoreParams_.l0bSize = compileInfo->l0BSize_;
        aicoreParams_.l0cSize = compileInfo->l0CSize_;
        npuArch_ = static_cast<NpuArch>(compileInfo->npuArch_);
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        aivNum_ = ascendcPlatform.GetCoreNumAiv();
        npuArch_ = ascendcPlatform.GetCurNpuArch();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, aicoreParams_.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, aicoreParams_.l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }
    OP_CHECK_IF(npuArch_ != NpuArch::DAV_3510,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "npuArch",
                                          std::to_string(static_cast<int32_t>(npuArch_)), "3510"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aicoreParams_.aicNum == 0U,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "aicNum", std::to_string(aicoreParams_.aicNum),
                                          "greater than 0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(aivNum_ == 0U || aivNum_ < 2UL * aicoreParams_.aicNum,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "aivNum", std::to_string(aivNum_),
                                          "at least 2 * aicNum=" + std::to_string(2UL * aicoreParams_.aicNum)),
                return ge::GRAPH_FAILED);
    const struct {
        const char* name;
        uint64_t size;
    } capacities[] = {{"UB", aicoreParams_.ubSize},
                      {"L1", aicoreParams_.l1Size},
                      {"L0A", aicoreParams_.l0aSize},
                      {"L0B", aicoreParams_.l0bSize},
                      {"L0C", aicoreParams_.l0cSize}};
    for (const auto& capacity : capacities) {
        OP_CHECK_IF(capacity.size == 0UL,
                    OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), capacity.name,
                                              std::to_string(capacity.size) + " bytes", "greater than 0 bytes"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(context_ == nullptr,
                OP_LOGE_FOR_INVALID_VALUE("GroupedMatmulSwigluQuantV2", "context", "nullptr", "not nullptr"),
                return ge::GRAPH_FAILED);
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "attrs", "nullptr", "not nullptr"),
                return ge::GRAPH_FAILED);

    const auto* smoothDesc = context_->GetOptionalInputDesc(SMOOTH_SCALE_INDEX);
    const auto* smoothShape = context_->GetOptionalInputShape(SMOOTH_SCALE_INDEX);
    OP_CHECK_IF(smoothDesc != nullptr && (smoothShape == nullptr || smoothShape->GetStorageShape().GetShapeSize() != 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "smoothScale",
                    smoothShape == nullptr ? "shape=nullptr" : ShapeToLogString(smoothShape->GetStorageShape()),
                    "A8W4 K-group tiling requires absent or empty smoothScale"),
                return ge::GRAPH_FAILED);

    const auto* xDesc = context_->GetInputDesc(X_INDEX);
    const auto* xShape = context_->GetInputShape(X_INDEX);
    const auto* xScaleDesc = context_->GetInputDesc(X_SCALE_INDEX);
    const auto* xScaleShape = context_->GetInputShape(X_SCALE_INDEX);
    const auto* groupListDesc = context_->GetInputDesc(GROUPLIST_INDEX);
    const auto* groupListShape = context_->GetInputShape(GROUPLIST_INDEX);
    const auto* weightInstances = context_->GetIrInputInstanceInfo(WEIGHT_INDEX);
    const auto* scaleInstances = context_->GetIrInputInstanceInfo(WEIGHT_SCALE_INDEX);
    OP_CHECK_IF(
        xDesc == nullptr || xShape == nullptr || xScaleDesc == nullptr || xScaleShape == nullptr ||
            groupListDesc == nullptr || groupListShape == nullptr || weightInstances == nullptr ||
            scaleInstances == nullptr || weightInstances->GetInstanceNum() == 0U ||
            scaleInstances->GetInstanceNum() != weightInstances->GetInstanceNum(),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "x/xScale/groupList/weight/weightScale",
            "missing metadata or weight/scale instance count=" +
                std::to_string(weightInstances == nullptr ? 0U : weightInstances->GetInstanceNum()) + "/" +
                std::to_string(scaleInstances == nullptr ? 0U : scaleInstances->GetInstanceNum()),
            "Required descriptors and shapes must exist; weight and weightScale lists must have equal nonzero lengths"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(xDesc->GetDataType() != ge::DT_INT8 || !IsPlainFormat(GetPrimaryStorageFormat(xDesc)) ||
                    xScaleDesc->GetDataType() != ge::DT_FLOAT || !IsPlainFormat(GetPrimaryStorageFormat(xScaleDesc)) ||
                    groupListDesc->GetDataType() != ge::DT_INT64 ||
                    !IsPlainFormat(GetPrimaryStorageFormat(groupListDesc)),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "x/xScale/groupList",
                    std::to_string(xDesc->GetDataType()) + "/" + std::to_string(xScaleDesc->GetDataType()) + "/" +
                        std::to_string(groupListDesc->GetDataType()),
                    "Require INT8/FLOAT/INT64 respectively, all in ND/NCL/NCHW; actual formats=" +
                        std::to_string(GetPrimaryStorageFormat(xDesc)) + "/" +
                        std::to_string(GetPrimaryStorageFormat(xScaleDesc)) + "/" +
                        std::to_string(GetPrimaryStorageFormat(groupListDesc))),
                return ge::GRAPH_FAILED);

    const auto* dequantMode = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DEQUANT_MODE);
    const auto* groupListType = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_GROUPLIST_TYPE);
    const auto* quantDtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_QUANT_DTYPE);
    const auto* transposeWeight = attrs->GetAttrPointer<bool>(ATTR_INDEX_TRANSPOSE_WEIGHT);
    const auto* swigluMode = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_SWIGLU_MODE);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const auto* yScaleDesc = context_->GetOutputDesc(Y_SCALE_INDEX);
    OP_CHECK_IF(
        dequantMode == nullptr || groupListType == nullptr || transposeWeight == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dequantMode/groupListType/transposeWeight",
                                              "missing attribute pointer", "All three required attributes must exist"),
        return ge::GRAPH_FAILED);
    const bool validQuantDtype = (quantDtype != nullptr && *quantDtype == static_cast<int64_t>(ge::DT_INT8)) ||
                                 (quantDtype == nullptr && yDesc != nullptr && yDesc->GetDataType() == ge::DT_INT8);
    const bool validOutputDescs =
        (yDesc == nullptr || (yDesc->GetDataType() == ge::DT_INT8 && IsPlainFormat(GetPrimaryStorageFormat(yDesc)))) &&
        (yScaleDesc == nullptr ||
         (yScaleDesc->GetDataType() == ge::DT_FLOAT && IsPlainFormat(GetPrimaryStorageFormat(yScaleDesc))));
    OP_CHECK_IF((*dequantMode != 0 && *dequantMode != 1) || (*groupListType != 0 && *groupListType != 1) ||
                    *transposeWeight || !validQuantDtype || (swigluMode != nullptr && *swigluMode != 0) ||
                    !validOutputDescs,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "dequantMode/groupListType/transposeWeight/quantDtype/swigluMode/output",
                    std::to_string(*dequantMode) + "/" + std::to_string(*groupListType) + "/" +
                        std::to_string(*transposeWeight) + "/" +
                        (quantDtype == nullptr ? "absent" : std::to_string(*quantDtype)) + "/" +
                        (swigluMode == nullptr ? "absent" : std::to_string(*swigluMode)) +
                        "/validOutputDescs=" + std::to_string(validOutputDescs),
                    "Require dequantMode and groupListType in {0,1}, transposeWeight=false, quantDtype=INT8 (or INT8 y "
                    "when absent), swigluMode=0; outputs INT8/FLOAT in ND/NCL/NCHW"),
                return ge::GRAPH_FAILED);

    const auto* weight0Shape = context_->GetDynamicInputShape(WEIGHT_INDEX, 0);
    const auto* scale0Shape = context_->GetDynamicInputShape(WEIGHT_SCALE_INDEX, 0);
    OP_CHECK_IF(
        weight0Shape == nullptr || scale0Shape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "weight/weightScale shape[0]", "nullptr", "not nullptr"),
        return ge::GRAPH_FAILED);

    const auto& xStorageShape = xShape->GetStorageShape();
    const auto& xScaleStorageShape = xScaleShape->GetStorageShape();
    const auto& groupListStorageShape = groupListShape->GetStorageShape();
    const auto& weightStorageShape = weight0Shape->GetStorageShape();
    const auto& scaleStorageShape = scale0Shape->GetStorageShape();
    OP_CHECK_IF(xStorageShape.GetDimNum() != DIM_2 || xScaleStorageShape.GetDimNum() != 1U ||
                    groupListStorageShape.GetDimNum() != 1U ||
                    (weightStorageShape.GetDimNum() != WEIGHT_NZ_MULTI_RANK &&
                     weightStorageShape.GetDimNum() != WEIGHT_NZ_SINGLE_RANK),
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x/xScale/groupList/weight",
                                             std::to_string(xStorageShape.GetDimNum()) + "/" +
                                                 std::to_string(xScaleStorageShape.GetDimNum()) + "/" +
                                                 std::to_string(groupListStorageShape.GetDimNum()) + "/" +
                                                 std::to_string(weightStorageShape.GetDimNum()),
                                             "2/1/1/(4 or 5)"),
                return ge::GRAPH_FAILED);

    const bool singleWeight = weightStorageShape.GetDimNum() == WEIGHT_NZ_SINGLE_RANK;
    const size_t scaleRank = (singleWeight ? DIM_2 : DIM_1) + static_cast<size_t>(*dequantMode);
    OP_CHECK_IF(scaleStorageShape.GetDimNum() != scaleRank || (singleWeight && weightInstances->GetInstanceNum() != 1U),
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "weightScale/weight instances",
                                             std::to_string(scaleStorageShape.GetDimNum()) + "/" +
                                                 std::to_string(weightInstances->GetInstanceNum()),
                                             std::to_string(scaleRank) + "/" + (singleWeight ? "1" : "nonzero")),
                return ge::GRAPH_FAILED);

    const int64_t m = xStorageShape.GetDim(0);
    const int64_t k = xStorageShape.GetDim(1);
    const int64_t n = scaleStorageShape.GetDim(scaleRank - 1U);
    const int64_t t = groupListStorageShape.GetDim(0);
    const int64_t e =
        singleWeight ? weightStorageShape.GetDim(0) : static_cast<int64_t>(weightInstances->GetInstanceNum());
    const int64_t g = *dequantMode == 0 ? 1 : scaleStorageShape.GetDim(scaleRank - DIM_2);
    OP_CHECK_IF(m > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPESIZE(context_->GetNodeName(), "x.M", std::to_string(m),
                                              "in [1, " + std::to_string(INT32_MAX) + "]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        xScaleStorageShape.GetDim(0) != m || m < 1 || k < MIN_K_SIZE || k >= MAX_K_SIZE || k % K_ALIGN != 0 ||
            n < MIN_N_SIZE || n > MAX_N_SIZE || n % N_ALIGN != 0 || e < 1 || e > MAX_EXPERT_NUM || t < 1 || t > e ||
            g < 1 || k % g != 0,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x/xScale/weight/weightScale/groupList",
            "M/K/N/E/T/G=" + std::to_string(m) + "/" + std::to_string(k) + "/" + std::to_string(n) + "/" +
                std::to_string(e) + "/" + std::to_string(t) + "/" + std::to_string(g) +
                ", xScale=" + ShapeToLogString(xScaleStorageShape),
            "Require xScale=[M], M>=1, 16<=K<20000 and K%16=0, 64<=N<=10240 and N%64=0, 1<=T<=E<=1024, G>=1 and K%G=0"),
        return ge::GRAPH_FAILED);

    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    const auto* yScaleShape = context_->GetOutputShape(Y_SCALE_INDEX);
    if (yShape != nullptr) {
        const auto& yStorageShape = yShape->GetStorageShape();
        OP_CHECK_IF(
            yStorageShape.GetDimNum() != DIM_2 || yStorageShape.GetDim(0) != m ||
                yStorageShape.GetDim(1) != n / SWIGLU_REDUCE_FACTOR,
            OP_LOGE_FOR_INVALID_SHAPE(context_->GetNodeName(), "y", ShapeToLogString(yStorageShape),
                                      "[" + std::to_string(m) + "," + std::to_string(n / SWIGLU_REDUCE_FACTOR) + "]"),
            return ge::GRAPH_FAILED);
    }
    if (yScaleShape != nullptr) {
        const auto& yScaleStorageShape = yScaleShape->GetStorageShape();
        OP_CHECK_IF(yScaleStorageShape.GetDimNum() != 1U || yScaleStorageShape.GetDim(0) != m,
                    OP_LOGE_FOR_INVALID_SHAPE(context_->GetNodeName(), "yScale", ShapeToLogString(yScaleStorageShape),
                                              "[" + std::to_string(m) + "]"),
                    return ge::GRAPH_FAILED);
    }

    const size_t offset = singleWeight ? 1U : 0U;
    for (size_t i = 0U; i < weightInstances->GetInstanceNum(); ++i) {
        const auto* wDescI = context_->GetDynamicInputDesc(WEIGHT_INDEX, i);
        const auto* sDescI = context_->GetDynamicInputDesc(WEIGHT_SCALE_INDEX, i);
        const auto* wShapeI = context_->GetDynamicInputShape(WEIGHT_INDEX, i);
        const auto* sShapeI = context_->GetDynamicInputShape(WEIGHT_SCALE_INDEX, i);
        OP_CHECK_IF(
            wDescI == nullptr || sDescI == nullptr || wShapeI == nullptr || sShapeI == nullptr,
            OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "weight/weightScale[" + std::to_string(i) + "] metadata",
                                      "nullptr", "not nullptr"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(wDescI->GetDataType() != ge::DT_INT4 || GetPrimaryStorageFormat(wDescI) != ge::FORMAT_FRACTAL_NZ ||
                        sDescI->GetDataType() != ge::DT_UINT64 || !IsPlainFormat(GetPrimaryStorageFormat(sDescI)),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context_->GetNodeName(), "weight/weightScale[" + std::to_string(i) + "]",
                        std::to_string(wDescI->GetDataType()) + "/" + std::to_string(sDescI->GetDataType()),
                        "Require INT4 in FRACTAL_NZ and UINT64 in ND/NCL/NCHW; actual formats=" +
                            std::to_string(GetPrimaryStorageFormat(wDescI)) + "/" +
                            std::to_string(GetPrimaryStorageFormat(sDescI))),
                    return ge::GRAPH_FAILED);
        const auto& shape = wShapeI->GetStorageShape();
        const auto& scaleShape = sShapeI->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != offset + WEIGHT_NZ_MULTI_RANK || shape.GetDim(offset) != n / N_ALIGN ||
                        shape.GetDim(offset + 1U) != k / K_ALIGN || shape.GetDim(offset + DIM_2) != K_ALIGN ||
                        shape.GetDim(offset + DIM_3) != N_ALIGN || scaleShape != scaleStorageShape ||
                        (singleWeight && scaleStorageShape.GetDim(0) != e),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context_->GetNodeName(), "weight/weightScale[" + std::to_string(i) + "]",
                        ShapeToLogString(shape) + "/" + ShapeToLogString(scaleShape),
                        "Require standard K16/N64 NZ weight for K=" + std::to_string(k) + ", N=" + std::to_string(n) +
                            ", E=" + std::to_string(e) + "; weightScale=" + ShapeToLogString(scaleStorageShape)),
                    return ge::GRAPH_FAILED);
    }

    data_.m = static_cast<uint64_t>(m);
    data_.n = static_cast<uint32_t>(n);
    data_.k = static_cast<uint32_t>(k);
    data_.groupNum = static_cast<uint32_t>(t);
    data_.quantGroupNum = static_cast<uint32_t>(g);
    data_.groupListType = static_cast<uint32_t>(*groupListType);
    data_.singleWeight = singleWeight ? 1U : 0U;
    return ge::GRAPH_SUCCESS;
}

bool GroupedMatmulSwigluQuantV2KGroupTiling::IsCapable()
{
    return npuArch_ == NpuArch::DAV_3510 && aicoreParams_.aicNum > 0 && aivNum_ >= 2UL * aicoreParams_.aicNum;
}

uint64_t GroupedMatmulSwigluQuantV2KGroupTiling::SelectL1KByGroup(uint32_t quantGroupNum, uint64_t groupK,
                                                                  uint64_t l1Size)
{
    const uint64_t alignedGroupK = CeilAlign<uint64_t>(groupK, KGROUP_L1_K_ALIGN);
    const bool useLongL1 = quantGroupNum == 1U && groupK >= KGROUP_PER_CHANNEL_L1_K &&
                           KGROUP_PER_CHANNEL_L1_K * (KGROUP_BASE_M + KGROUP_BASE_H) <= l1Size / 2UL;
    if (useLongL1) {
        return KGROUP_PER_CHANNEL_L1_K;
    }
    if (alignedGroupK < KGROUP_L1_K_SMALL) {
        return alignedGroupK;
    }
    if (alignedGroupK < KGROUP_L1_K_MEDIUM) {
        return KGROUP_L1_K_SMALL;
    }
    if (alignedGroupK < KGROUP_L1_K_LARGE) {
        return KGROUP_L1_K_MEDIUM;
    }
    return KGROUP_L1_K_LARGE;
}

bool GroupedMatmulSwigluQuantV2KGroupTiling::CheckOnChipMemoryBudget(uint64_t kl) const
{
    // Match Blaze::Epilogue::Block::BlockEpilogueDequantSwiglu Stage-1 UB layout byte-for-byte.
    const uint64_t halfRows = KGROUP_BASE_M / 2UL;
    const uint64_t planeBytes = halfRows * KGROUP_BASE_H * sizeof(int32_t);
    const uint64_t scaleBytes = 2UL * KGROUP_BASE_H * (sizeof(uint64_t) + sizeof(float));
    const uint64_t tokenBytes = CeilAlign<uint64_t>(halfRows, KGROUP_FP32_BLOCK_ELEMS) * sizeof(float);
    const uint64_t stage1UbBytes = KGROUP_STAGE1_PLANE_COUNT * planeBytes + scaleBytes + tokenBytes;

    // BlockMmad places both L0A and L0B ping-pong slots at halfL0ASize.
    const uint64_t l0SlotOffset = aicoreParams_.l0aSize / 2UL;
    const uint64_t l0aTileBytes = KGROUP_BASE_M * KGROUP_BASE_K;
    const uint64_t l0bTileBytes = KGROUP_BASE_H * KGROUP_BASE_K;
    const uint64_t l0cTileBytes = KGROUP_BASE_M * KGROUP_BASE_H * sizeof(int32_t);
    const uint64_t l1TileBytes = kl * (KGROUP_BASE_M + KGROUP_BASE_H);

    return l0aTileBytes <= l0SlotOffset && l0bTileBytes <= l0SlotOffset &&
           l0SlotOffset + l0bTileBytes <= aicoreParams_.l0bSize && l0cTileBytes <= aicoreParams_.l0cSize / 2UL &&
           l1TileBytes <= aicoreParams_.l1Size / 2UL && stage1UbBytes <= aicoreParams_.ubSize;
}

bool GroupedMatmulSwigluQuantV2KGroupTiling::ComputeQuantRowsPerPass(uint64_t h, uint32_t& quantRowsPerPass) const
{
    const uint64_t tasks = 2UL * aicoreParams_.aicNum;
    const uint64_t rowsPerTask = data_.m / tasks + static_cast<uint64_t>(data_.m % tasks != 0UL);
    const uint64_t upper = std::min(
        {KGROUP_MAX_COPY_BLOCKS, KGROUP_MAX_COPY_BYTES / h, KGROUP_MAX_COPY_BYTES / sizeof(float), rowsPerTask});
    const uint64_t pitch = CeilAlign<uint64_t>(h, KGROUP_VECTOR_FLOATS);
    // Match Blaze::Epilogue::Block::BlockEpiloguePerTokenQuant double-buffered UB check.
    auto quantUbBytes = [pitch, h](uint64_t rows) {
        const uint64_t slotBytes = CeilAlign<uint64_t>(rows * pitch * sizeof(float), KGROUP_VECTOR_BYTES) +
                                   CeilAlign<uint64_t>(rows * h, KGROUP_VECTOR_BYTES) +
                                   CeilAlign<uint64_t>(rows * sizeof(float), KGROUP_VECTOR_BYTES);
        return KGROUP_QUANT_SLOT_COUNT * slotBytes + KGROUP_VECTOR_BYTES;
    };
    if (upper == 0UL || quantUbBytes(1UL) > aicoreParams_.ubSize) {
        return false;
    }
    uint64_t low = 1UL;
    uint64_t high = upper;
    while (low < high) {
        const uint64_t mid = low + (high - low + 1UL) / 2UL;
        if (quantUbBytes(mid) <= aicoreParams_.ubSize) {
            low = mid;
        } else {
            high = mid - 1UL;
        }
    }
    quantRowsPerPass = static_cast<uint32_t>(low);
    return true;
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::DoOpTiling()
{
    const uint64_t h = static_cast<uint64_t>(data_.n) / 2UL;
    const uint64_t groupK = static_cast<uint64_t>(data_.k) / static_cast<uint64_t>(data_.quantGroupNum);
    const uint64_t kl = SelectL1KByGroup(data_.quantGroupNum, groupK, aicoreParams_.l1Size);
    OP_CHECK_IF(!CheckOnChipMemoryBudget(kl),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "L1 K", std::to_string(kl),
                    "Tile must fit UB/L1/L0A/L0B/L0C capacities in bytes=" + std::to_string(aicoreParams_.ubSize) +
                        "/" + std::to_string(aicoreParams_.l1Size) + "/" + std::to_string(aicoreParams_.l0aSize) + "/" +
                        std::to_string(aicoreParams_.l0bSize) + "/" + std::to_string(aicoreParams_.l0cSize)),
                return ge::GRAPH_FAILED);

    data_.baseM = static_cast<uint32_t>(KGROUP_BASE_M);
    data_.baseH = static_cast<uint32_t>(KGROUP_BASE_H);
    data_.baseK = static_cast<uint32_t>(KGROUP_BASE_K);
    data_.kAL1 = static_cast<uint32_t>(kl);
    data_.kBL1 = static_cast<uint32_t>(kl);

    uint32_t quantRowsPerPass = 0U;
    OP_CHECK_IF(!ComputeQuantRowsPerPass(h, quantRowsPerPass),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "Stage-2 row width", std::to_string(h),
                    "At least one quantization row must fit in " + std::to_string(aicoreParams_.ubSize) + " UB bytes"),
                return ge::GRAPH_FAILED);
    data_.quantRowsPerPass = quantRowsPerPass;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::GetWorkspaceSize()
{
    const uint64_t swigluWorkspaceOffset =
        GroupedMatmulSwigluQuantV2KGroup::CalcSwigluWorkspaceOffset(data_.groupNum, data_.k, data_.n);
    const uint64_t rowBytes = (static_cast<uint64_t>(data_.n) / 2UL) * sizeof(float);
    const uint64_t maxUserBytes =
        FloorAlign<uint64_t>(std::numeric_limits<size_t>::max() - static_cast<size_t>(SYS_WORKSPACE_SIZE),
                             GroupedMatmulSwigluQuantV2KGroup::KGROUP_WORKSPACE_ALIGN);
    OP_CHECK_IF(swigluWorkspaceOffset > maxUserBytes || data_.m > (maxUserBytes - swigluWorkspaceOffset) / rowBytes,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "workspace",
                    "offset=" + std::to_string(swigluWorkspaceOffset) + " bytes" + ", rows=" + std::to_string(data_.m) +
                        ", rowBytes=" + std::to_string(rowBytes) + " bytes",
                    "User workspace must not exceed " + std::to_string(maxUserBytes) + " bytes"),
                return ge::GRAPH_FAILED);
    const uint64_t end = CeilAlign<uint64_t>(swigluWorkspaceOffset + data_.m * rowBytes,
                                             GroupedMatmulSwigluQuantV2KGroup::KGROUP_WORKSPACE_ALIGN);
    size_t* workspaces = context_->GetWorkspaceSizes(1U);
    OP_CHECK_IF(workspaces == nullptr,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "workspaces", "nullptr", "not nullptr"),
                return ge::GRAPH_FAILED);
    workspaces[0] = static_cast<size_t>(end + SYS_WORKSPACE_SIZE);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedMatmulSwigluQuantV2KGroupTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(GMM_SWIGLU_QUANT_NO_TRANS, GMM_SWIGLU_QUANT_NO_TRANS,
                              GMM_SWIGLU_QUANT_TENSOR_LEVEL_KERNEL_TYPE);
}

ge::graphStatus GroupedMatmulSwigluQuantV2KGroupTiling::PostTiling()
{
    context_->SetBlockDim(aicoreParams_.aicNum);
    context_->SetScheduleMode(BATCH_MODE_SCHEDULE);
    OP_CHECK_IF(
        sizeof(data_) % sizeof(uint64_t) != 0U,
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "tilingDataSize", std::to_string(sizeof(data_)) + " bytes",
                                  "a multiple of " + std::to_string(sizeof(uint64_t)) + " bytes"),
        return ge::GRAPH_FAILED);
    auto* rawTiling = context_->GetRawTilingData();
    OP_CHECK_IF(rawTiling == nullptr || rawTiling->GetData() == nullptr || rawTiling->GetCapacity() < sizeof(data_),
                OP_LOGE_FOR_INVALID_VALUE(
                    context_->GetNodeName(), "rawTilingData capacity",
                    rawTiling == nullptr ?
                        "nullptr" :
                        (rawTiling->GetData() == nullptr ? "data=nullptr" :
                                                           std::to_string(rawTiling->GetCapacity()) + " bytes"),
                    "at least " + std::to_string(sizeof(data_)) + " bytes with nonnull data"),
                return ge::GRAPH_FAILED);
    const errno_t ret = memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(), &data_, sizeof(data_));
    OP_CHECK_IF(ret != EOK,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "memcpy_s return value", std::to_string(ret),
                                          std::to_string(EOK)),
                return ge::GRAPH_FAILED);
    rawTiling->SetDataSize(sizeof(data_));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
