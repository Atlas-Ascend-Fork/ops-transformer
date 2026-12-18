/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file compressor_grad_tiling.cpp
 * \brief
 */

#include <functional>
#include <limits>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "compressor_grad_tiling.h"

using namespace ge;

// arch35(PyPTO) tiling 依赖 codegen 生成头（构建侧 force-include，见 op_host/CMakeLists.txt），
// 仅在 ascend950/ascend350/ascend960dt 参与构建（COMPRESSOR_GRAD_HAS_ARCH35）时编译本实现；arch22 走
// op_host/arch22/compressor_grad_tiling.cpp，入口注册见 compressor_grad_tiling_register.cpp。
#ifdef COMPRESSOR_GRAD_HAS_ARCH35
#ifdef ASCENDC_OP_TEST
#define CMP_GRAD_EXTERN_C extern "C"
#else
#define CMP_GRAD_EXTERN_C
#endif
namespace optiling {
namespace {

// cu_seqlens 首维恒等于 batchSize + 1，因此至少为 1（为 0 时 batchSize 会下溢）
constexpr uint32_t CU_SEQLENS_MIN_DIM0 = 1;

std::string CompressorGradLayoutTypeToStr(LayoutType layout)
{
    switch (layout) {
        case LayoutType::LAYOUT_BSH:
            return "BSH";
        case LayoutType::LAYOUT_TH:
            return "TH";
        default:
            return "UNKNOWN_LAYOUT";
    }
}

void LogErrorDtypeSupport(const std::vector<ge::DataType>& expectDtypeList, const ge::DataType& actualDtype,
                          const std::string& name, const char* opName)
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectDtypeList.size(); ++i) {
        oss << TypeUtils::DataTypeToSerialString(expectDtypeList[i]);
        if (i < expectDtypeList.size() - 1) {
            oss << ", ";
        }
    }
    OP_LOGE_FOR_INVALID_DTYPE(opName, name, TypeUtils::DataTypeToSerialString(actualDtype), oss.str());
}

ge::graphStatus LogErrorShapeConsistency(const std::string& name, const gert::StorageShape* shape,
                                         const uint32_t& dimNum, const std::string& subName, const uint64_t& expectNum,
                                         const char* opName)
{
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    const int64_t actualNum = shape->GetStorageShape().GetDim(dimNum);
    OP_CHECK_IF(actualNum < 0 || static_cast<uint64_t>(actualNum) != expectNum,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, name, "dim " + std::to_string(dimNum) + "=" + std::to_string(actualNum),
                    "should be equal to " + subName + ": " + std::to_string(expectNum)),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

struct ShapeCheckItem {
    const char* tensorName;
    const gert::StorageShape* shape;
    uint32_t dimIdx;
    const char* expectName;
    uint64_t expectValue;
};

static ge::graphStatus CheckShapeList(const char* opName, const ShapeCheckItem* items, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (LogErrorShapeConsistency(items[i].tensorName, items[i].shape, items[i].dimIdx, items[i].expectName,
                                     items[i].expectValue, opName) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ── 辅助函数：检查单个 tensor 的 shape 和 desc 均不为空 ──
static ge::graphStatus CheckTensorShapeAndDesc(const char* opName, const char* tensorName,
                                               const gert::CompileTimeTensorDesc* desc, const gert::StorageShape* shape)
{
    OP_CHECK_IF(shape == nullptr, OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, tensorName, "shape is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(desc == nullptr, OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, tensorName, "desc is nullptr"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

struct TensorCheckItem {
    const char* name;
    const gert::CompileTimeTensorDesc* desc;
    const gert::StorageShape* shape;
};

static ge::graphStatus CheckTensorList(const char* opName, const TensorCheckItem* items, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (CheckTensorShapeAndDesc(opName, items[i].name, items[i].desc, items[i].shape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus CompressorGradTilingImpl::ConvertRequiredParams(gert::TilingContext& context,
                                                                CompressorGradContext& compressorGradContext)
{
    compressorGradContext.x.desc = context.GetRequiredInputDesc(TOKEN_X_INPUT_INDEX);
    compressorGradContext.x.shape = context.GetRequiredInputShape(TOKEN_X_INPUT_INDEX);
    OP_CHECK_IF(compressorGradContext.x.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), X_NAME, "shape is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compressorGradContext.x.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), X_NAME, "desc is nullptr"),
                return ge::GRAPH_FAILED);
    compressorGradContext.wkv.desc = context.GetRequiredInputDesc(WEIGHT_KV_INPUT_INDEX);
    compressorGradContext.wkv.shape = context.GetRequiredInputShape(WEIGHT_KV_INPUT_INDEX);
    compressorGradContext.wgate.desc = context.GetRequiredInputDesc(WEIGHT_WGATE_INPUT_INDEX);
    compressorGradContext.wgate.shape = context.GetRequiredInputShape(WEIGHT_WGATE_INPUT_INDEX);
    compressorGradContext.dCmpKv.desc = context.GetRequiredInputDesc(D_CMP_KV_INPUT_INDEX);
    compressorGradContext.dCmpKv.shape = context.GetRequiredInputShape(D_CMP_KV_INPUT_INDEX);
    compressorGradContext.softmaxScore.desc = context.GetRequiredInputDesc(SOFTMAX_SCORE_INPUT_INDEX);
    compressorGradContext.softmaxScore.shape = context.GetRequiredInputShape(SOFTMAX_SCORE_INPUT_INDEX);
    compressorGradContext.kv.desc = context.GetRequiredInputDesc(KV_INPUT_INDEX);
    compressorGradContext.kv.shape = context.GetRequiredInputShape(KV_INPUT_INDEX);

    compressorGradContext.dX.desc = context.GetOutputDesc(D_X_OUTPUT_INDEX);
    compressorGradContext.dX.shape = context.GetOutputShape(D_X_OUTPUT_INDEX);
    compressorGradContext.dWkv.desc = context.GetOutputDesc(D_WKV_OUTPUT_INDEX);
    compressorGradContext.dWkv.shape = context.GetOutputShape(D_WKV_OUTPUT_INDEX);
    compressorGradContext.dWgate.desc = context.GetOutputDesc(D_WGATE_OUTPUT_INDEX);
    compressorGradContext.dWgate.shape = context.GetOutputShape(D_WGATE_OUTPUT_INDEX);
    compressorGradContext.dApe.desc = context.GetOutputDesc(D_APE_OUTPUT_INDEX);
    compressorGradContext.dApe.shape = context.GetOutputShape(D_APE_OUTPUT_INDEX);

    compressorGradContext.dtype = compressorGradContext.x.desc->GetDataType();
    auto xDimNum = compressorGradContext.x.shape->GetStorageShape().GetDimNum();
    if (xDimNum == COMPRESSOR_GRAD_DIM_NUM_3) {
        compressorGradContext.layout = LayoutType::LAYOUT_BSH;
    } else if (xDimNum == COMPRESSOR_GRAD_DIM_NUM_2) {
        compressorGradContext.layout = LayoutType::LAYOUT_TH;
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_.c_str(), X_NAME, std::to_string(xDimNum),
                                                 "x dimension should be 2 or 3");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void CompressorGradTilingImpl::ConvertOptionalParams(gert::TilingContext& context,
                                                     CompressorGradContext& compressorGradContext)
{
    compressorGradContext.cuSeqlens.desc = context.GetOptionalInputDesc(CU_SEQ_LEN_INPUT_INDEX);
    compressorGradContext.cuSeqlens.shape = context.GetOptionalInputShape(CU_SEQ_LEN_INPUT_INDEX);
    compressorGradContext.seqUsed.desc = context.GetOptionalInputDesc(SEQ_USED_INPUT_INDEX);
    compressorGradContext.seqUsed.shape = context.GetOptionalInputShape(SEQ_USED_INPUT_INDEX);
    compressorGradContext.startPos.desc = context.GetOptionalInputDesc(START_POS_INPUT_INDEX);
    compressorGradContext.startPos.shape = context.GetOptionalInputShape(START_POS_INPUT_INDEX);
}

ge::graphStatus CompressorGradTilingImpl::ConvertContext(gert::TilingContext& context)
{
    CompressorGradContext& compressorGradContext = *context_;
    OP_LOGI(opName_.c_str(), "getting context");

    compressorGradContext.opType = context.GetNodeType();
    compressorGradContext.platformInfo = context.GetPlatformInfo();
    OP_CHECK_IF(ConvertRequiredParams(context, compressorGradContext) != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    ConvertOptionalParams(context, compressorGradContext);

    auto attrs = context.GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "attrs", "got from ge is nullptr"),
                return ge::GRAPH_FAILED);
    const int64_t* coffPtr = attrs->GetAttrPointer<int64_t>(COFF_ATTR_INDEX);
    if (coffPtr != nullptr) {
        coffValue_ = *coffPtr;
    }
    const int64_t* cmpRatioPtr = attrs->GetAttrPointer<int64_t>(CMP_RATIO_ATTR_INDEX);
    OP_CHECK_IF(cmpRatioPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_.c_str(), CMP_RATIO_NAME),
                return ge::GRAPH_FAILED);
    cmpRatioValue_ = *cmpRatioPtr;
    compressorGradContext.enableApe = attrs->GetAttrPointer<bool>(ENABLE_APE_ATTR_INDEX);
    compressorGradContext.hasApe = (compressorGradContext.enableApe == nullptr || *compressorGradContext.enableApe);

    OP_CHECK_IF(context.GetWorkspaceSizes(1) == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "workSpaceSize", "got from ge is nullptr"),
                return ge::GRAPH_FAILED);
    compressorGradContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::GetNpuInfo()
{
    OP_CHECK_IF(context_->platformInfo == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "platformInfo", "is nullptr"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    isArch92_ = (npuArch == NpuArch::DAV_9201) || (npuArch == NpuArch::DAV_9202);
    OP_CHECK_IF(aicNum_ == 0 || aivNum_ == 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "aicNum/aivNum", "num of core obtained is 0"),
                return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::SetBaseInfo()
{
    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3) {
        baseParams_.batchSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0);
        baseParams_.seqSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_1);
        baseParams_.hiddenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_2);
        const uint64_t tokenSize = static_cast<uint64_t>(baseParams_.batchSize) * baseParams_.seqSize;
        OP_CHECK_IF(tokenSize > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), "tokenSize", std::to_string(tokenSize),
                                                          "B*S must be within the uint32 range"),
                    return ge::GRAPH_FAILED);
        baseParams_.tokenSize = static_cast<uint32_t>(tokenSize);
    } else {
        baseParams_.batchSize = context_->cuSeqlens.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0) - 1;
        baseParams_.tokenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0);
        baseParams_.hiddenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_1);
        // TH 每条序列长度由 cu_seqlens 给出，没有统一的 seqSize：置 0，kernel 侧按 layout 分支取用
        baseParams_.seqSize = 0;
    }

    baseParams_.headDim = context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0) / coff_;
    baseParams_.usedCoreNum = aicNum_;
    OP_LOGI(opName_.c_str(), "[TILING] bSize:%u  tSize:%u cmpRatio:%u coff:%u", baseParams_.batchSize,
            baseParams_.tokenSize, baseParams_.cmpRatio, coff_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CalcWorkSpace()
{
    constexpr uint32_t mm1ResElemSize = 4; // 4: fp32（sizeof(float)）

    uint32_t cmpRatio = baseParams_.cmpRatio;
    uint32_t headDim = baseParams_.headDim;
    uint32_t hiddenSize = baseParams_.hiddenSize;
    uint32_t cubeCoreNum = aicNum_;
    // KHS (K half split, coff=1 & cmpRatio=2 & heaDim=512): 组内 K 左右半区x行半区 2x2
    // (groupSize 4->2、窗口 = 1 chunk、cubeM 256->128, dX ws 减半)。
    // 仅 arch92 kernel 实现KHS。
    // tile大小 128 * 256 -> 256 * 128, 总大小不变。
    // groupSize 减半，x, dX, dW 搬运、合并次数减半，获得性能收益。
    const bool khsSplit = isArch92_ && (coff_ == 1) && (cmpRatio == 2) && (headDim == D_BASE_SIZE * 4);
    uint32_t groupSize = headDim / D_BASE_SIZE / (khsSplit ? 2 : 1); // 与 kernel groupSize 一致
    uint32_t groupNum = cubeCoreNum / groupSize;
    uint32_t cmpSize = coff_ * cmpRatio * headDim;
    uint32_t totalHeadDim = coff_ * headDim;
    uint32_t coffCoef = COFF_MAX / coff_;
    // khsSplit时，dX每核容量减半
    uint32_t cubeMBaseSIze = M_BASE_SIZE * COFF_MAX / (khsSplit ? 2 : 1);
    uint32_t dealScNum = D_BASE_SIZE / cmpRatio;
    uint32_t groupDealScNum = dealScNum * coffCoef / (khsSplit ? 2 : 1);
    uint32_t groupRowStride = groupDealScNum * cmpRatio + (coff_ - 1) * cmpRatio; // 与 kernel 一致
    uint32_t dbRatio = DB_RATIO;

    // 与 kernel 的 workspace 指针链逐分区对齐（元素数，FP32）:
    //   ape / dWkv / dWgate 单缓冲；dX / x / dXCache 按 dbRatio=2 双缓冲
    uint64_t apeWorkSpaceSize = static_cast<uint64_t>(groupNum) * cmpSize * coffCoef;
    uint64_t dXWorkSpaceSize = static_cast<uint64_t>(dbRatio) * cubeCoreNum * cubeMBaseSIze * hiddenSize;
    uint64_t dWeightWorkSpaceSize = static_cast<uint64_t>(groupNum) * totalHeadDim * hiddenSize;
    // dWkv / dWGate 各占一份 dWeightWorkSpaceSize
    uint64_t xWorkSpaceSize = static_cast<uint64_t>(dbRatio) * groupNum * groupRowStride * hiddenSize * groupSize;
    uint64_t dXCacheWorkSpaceSize = static_cast<uint64_t>(dbRatio) * cmpRatio * hiddenSize;

    workspaceSize_ = libapiSize_;
    workspaceSize_ += (apeWorkSpaceSize + dXWorkSpaceSize + dWeightWorkSpaceSize * WEIGHT_NUM + xWorkSpaceSize +
                       dXCacheWorkSpaceSize) *
                      mm1ResElemSize;

    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }

    OP_LOGI(opName_.c_str(), "Tiling info: workspaceSize = %zu (ape=%llu dx=%llu dw=%llu x=%llu dxcache=%llu)",
            workspaceSize_, apeWorkSpaceSize, dXWorkSpaceSize, dWeightWorkSpaceSize * WEIGHT_NUM, xWorkSpaceSize,
            dXCacheWorkSpaceSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::GenTilingKey() const
{
    // 0:BF16, 1:FP16
    uint8_t dtype = 0;
    // 0: BSH 1:TH
    uint8_t layout = 0;

    auto xDtype = context_->x.desc->GetDataType();
    if (xDtype == ge::DT_BF16) {
        dtype = 0;
    } else if (xDtype == ge::DT_FLOAT16) {
        dtype = 1;
    }
    auto xDimNum = context_->x.shape->GetStorageShape().GetDimNum();
    if (xDimNum == COMPRESSOR_GRAD_DIM_NUM_3) {
        layout = 0;
    } else {
        layout = 1;
    }

    uint8_t enableApe = context_->hasApe ? 1 : 0;
    // 通过 ASCENDC 宏编码 tilingKey（force-include 的 codegen 生成头
    // CompressorGradTilingKey_tilingkey.h 声明位布局，与 PyPTO 一致：
    // Coff(2bit) | Layout(1bit) | DataType(2bit) | EnableApe(1bit)，UINT 值自动映射为索引）
    context_->tilingKey = GET_TPL_TILING_KEY(coff_, layout, dtype, enableApe);

    OP_LOGI(opName_.c_str(), "dtype:%hhu layout:%hhu coff:%hhu enableApe:%hhu", dtype, layout, coff_, enableApe);
    OP_LOGI(opName_.c_str(), "tilingKey:%llu", context_->tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDimNumInLayoutSupport(const std::string& layout,
                                                                     const gert::StorageShape* shape,
                                                                     const std::string& name) const
{
    const auto& dimIt = LAYOUT_DIM_MAP.find(layout);
    OP_CHECK_IF(shape->GetStorageShape().GetDimNum() != dimIt->second,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName_.c_str(), name, std::to_string(shape->GetStorageShape().GetDimNum()),
                    "when layout is " + layout + ", dimension should be " + std::to_string(dimIt->second)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDtypeSupport(const gert::CompileTimeTensorDesc* desc,
                                                            const std::string& name) const
{
    if (desc != nullptr) {
        const auto& it = DTYPE_SUPPORT_MAP.find(name);
        OP_CHECK_IF(it == DTYPE_SUPPORT_MAP.end(),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_.c_str(), name, "datatype support list should be specified in DTYPE_SUPPORT_MAP"),
                    return ge::GRAPH_FAILED);
        auto& expectDtypeList = it->second;
        OP_CHECK_IF(
            std::find(expectDtypeList.begin(), expectDtypeList.end(), desc->GetDataType()) == expectDtypeList.end(),
            LogErrorDtypeSupport(expectDtypeList, desc->GetDataType(), name, opName_.c_str()), return ge::GRAPH_FAILED);
        // 本算子仅支持 ND 格式
        const ge::Format format = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
        OP_CHECK_IF(format != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(opName_.c_str(), name, std::string(ge::GetFormatName(format)),
                                               ge::GetFormatName(ge::FORMAT_ND)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDimNumSupport(const gert::StorageShape* shape,
                                                             const std::string& name) const
{
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto& it = DIM_NUM_MAP.find(name);
    OP_CHECK_IF(it == DIM_NUM_MAP.end(),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), name,
                                                         "dim number support list should be specified in DIM_NUM_MAP"),
                return ge::GRAPH_FAILED);
    auto& expectDimNumList = it->second;
    OP_CHECK_IF(
        std::find(expectDimNumList.begin(), expectDimNumList.end(), shape->GetStorageShape().GetDimNum()) ==
            expectDimNumList.end(),
        [&]() {
            std::ostringstream oss;
            for (size_t i = 0; i < expectDimNumList.size(); ++i) {
                oss << expectDimNumList[i];
                if (i < expectDimNumList.size() - 1) {
                    oss << " or ";
                }
            }
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_.c_str(), name,
                                                     std::to_string(shape->GetStorageShape().GetDimNum()),
                                                     name + " dimension should be " + oss.str());
        }(),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaX() const
{
    const auto layout = CompressorGradLayoutTypeToStr(context_->layout);
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->x.desc, X_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->x.shape, X_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumInLayoutSupport(layout, context_->x.shape, X_NAME)) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context_->x.shape->GetStorageShape();
    if (context_->layout == LayoutType::LAYOUT_BSH) {
        const int64_t batchSize = xShape.GetDim(COMPRESSOR_GRAD_DIM_INDEX_0);
        OP_CHECK_IF(batchSize < 0 || batchSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 0=" + std::to_string(batchSize),
                                                          "B should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
        const int64_t seqSize = xShape.GetDim(COMPRESSOR_GRAD_DIM_INDEX_1);
        OP_CHECK_IF(seqSize < 0 || seqSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 1=" + std::to_string(seqSize),
                                                          "S should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
    } else {
        const int64_t tokenSize = xShape.GetDim(COMPRESSOR_GRAD_DIM_INDEX_0);
        OP_CHECK_IF(tokenSize < 0 || tokenSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 0=" + std::to_string(tokenSize),
                                                          "T should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
    }
    const size_t hiddenIdx = xShape.GetDimNum() - 1;
    const int64_t hiddenSize = xShape.GetDim(hiddenIdx);
    OP_CHECK_IF(
        hiddenSize > MAX_HIDDEN_SIZE || hiddenSize < MIN_HIDDEN_SIZE || hiddenSize % ALIGN_FACTOR_HIDDEN_SIZE != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), "hidden_size", std::to_string(hiddenSize),
                                              "should be within [" + std::to_string(MIN_HIDDEN_SIZE) + ", " +
                                                  std::to_string(MAX_HIDDEN_SIZE) + "] and be 512-aligned"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaWkv() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->wkv.desc, WKV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->wkv.shape, WKV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t headDim = context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0) / coff_;
    OP_CHECK_IF(std::find(HEAD_DIM.begin(), HEAD_DIM.end(), headDim) == HEAD_DIM.end(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName_.c_str(), WKV_NAME,
                    "dim " + std::to_string(COMPRESSOR_GRAD_DIM_INDEX_0) + "=" +
                        std::to_string(context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0)),
                    "headDim (wkv dim0 / coff) should be " + std::to_string(HEAD_DIM[0]) + " or " +
                        std::to_string(HEAD_DIM[1])),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaWgate() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->wgate.desc, WGATE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->wgate.shape, WGATE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaDCmpKv() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->dCmpKv.desc, D_CMP_KV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->dCmpKv.shape, D_CMP_KV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaSoftmaxScore() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->softmaxScore.desc, SOFTMAX_SCORE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->softmaxScore.shape, SOFTMAX_SCORE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaKV() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->kv.desc, KV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->kv.shape, KV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaCuSeqlens() const
{
    if (context_->cuSeqlens.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->cuSeqlens.desc, CU_SEQLENS_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->cuSeqlens.shape, CU_SEQLENS_NAME)) {
        return ge::GRAPH_FAILED;
    }
    constexpr uint32_t CU_SEQLENS_MIN_DIM0 = 1;
    // cuSeqlens 首维等于 batchSize + 1，因此不可能为 0：为 0 时 batchSize = 首维 - 1 会下溢，
    // 后续 seqused / start_pos 的 batchSize 一致性校验会报出与入参无关的错误，故在此提前拦截
    const int64_t cuSeqlensDim0 = context_->cuSeqlens.shape->GetStorageShape().GetDim(COMPRESSOR_GRAD_DIM_INDEX_0);
    OP_CHECK_IF(cuSeqlensDim0 < CU_SEQLENS_MIN_DIM0 || cuSeqlensDim0 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName_.c_str(), CU_SEQLENS_NAME, "dim 0=" + std::to_string(cuSeqlensDim0),
                    std::string(CU_SEQLENS_NAME) + " dim 0 should be equal to batchSize+1, therefore not less than " +
                        std::to_string(CU_SEQLENS_MIN_DIM0) + " and within the uint32 range"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaSeqused() const
{
    if (context_->seqUsed.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->seqUsed.desc, SEQUSED_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->seqUsed.shape, SEQUSED_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaStartPos() const
{
    if (context_->startPos.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->startPos.desc, START_POS_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->startPos.shape, START_POS_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaDX() const
{
    if (context_->dX.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->dX.desc, D_X_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->dX.shape, D_X_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaDWkv() const
{
    if (context_->dWkv.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->dWkv.desc, D_WKV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->dWkv.shape, D_WKV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaDWgate() const
{
    if (context_->dWgate.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->dWgate.desc, D_WGATE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->dWgate.shape, D_WGATE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSingleParaDApe() const
{
    if (context_->dApe.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->dApe.desc, D_APE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->dApe.shape, D_APE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::SetAttrInfo()
{
    coff_ = static_cast<uint8_t>(coffValue_);
    baseParams_.cmpRatio = static_cast<uint32_t>(cmpRatioValue_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckAttrs() const
{
    OP_CHECK_IF(cmpRatioValue_ < MIN_CMP_RATIO || cmpRatioValue_ > MAX_CMP_RATIO,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), CMP_RATIO_NAME, std::to_string(cmpRatioValue_),
                                                      std::string(CMP_RATIO_NAME) + " should be within [" +
                                                          std::to_string(MIN_CMP_RATIO) + ", " +
                                                          std::to_string(MAX_CMP_RATIO) + "]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(coffValue_ != static_cast<int64_t>(COFF_VALUE) && coffValue_ != static_cast<int64_t>(COFF_MAX),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), COFF_NAME, std::to_string(coffValue_),
                                                      std::string(COFF_NAME) + " should be 1 or 2"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistency() const
{
    // 段数维期望值：BSH 为 ceil(S/cmp_ratio)，TH 为 min(T, T/cmp_ratio + B)
    uint64_t compressSeqSize = 0U;
    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_2) {
        compressSeqSize = std::min<uint64_t>(
            baseParams_.tokenSize,
            static_cast<uint64_t>(baseParams_.tokenSize) / baseParams_.cmpRatio + baseParams_.batchSize);
    } else {
        compressSeqSize = Ops::Base::CeilDiv<uint64_t>(baseParams_.seqSize, baseParams_.cmpRatio);
    }
    if (CheckShapeConsistencyCommon() != ge::GRAPH_SUCCESS ||
        CheckShapeConsistencyLayoutTH(compressSeqSize) != ge::GRAPH_SUCCESS ||
        CheckShapeConsistencyLayoutBSH(compressSeqSize) != ge::GRAPH_SUCCESS ||
        CheckShapeConsistencyWeightGrad() != ge::GRAPH_SUCCESS ||
        CheckShapeConsistencyDataGrad() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistencyCommon() const
{
    auto coffD = static_cast<uint64_t>(coff_) * baseParams_.headDim;
    // 公共部分：cuSeqlens/seqUsed/startPos + wkv/wgate 的 hiddenSize 和 coff*headDim
    const ShapeCheckItem commonChecks[] = {
        {"cuSeqlens", context_->cuSeqlens.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize+1",
         static_cast<uint64_t>(baseParams_.batchSize) + 1U},
        {"seqUsed", context_->seqUsed.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize", baseParams_.batchSize},
        {"startPos", context_->startPos.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize", baseParams_.batchSize},
        {"wkv", context_->wkv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "hiddenSize", baseParams_.hiddenSize},
        {"wgate", context_->wgate.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "hiddenSize", baseParams_.hiddenSize},
        {"wkv", context_->wkv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "coff*headDim", coffD},
        {"wgate", context_->wgate.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "coff*headDim", coffD},
    };
    if (CheckShapeList(opName_.c_str(), commonChecks, sizeof(commonChecks) / sizeof(commonChecks[0])) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistencyLayoutTH(const uint32_t compressSeqSize) const
{
    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_2 &&
        context_->dCmpKv.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_2 &&
        context_->softmaxScore.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3 &&
        context_->kv.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3) {
        const ShapeCheckItem checks2D[] = {
            {"dCmpKv", context_->dCmpKv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "min(T,T//cmp_ratio+B)", compressSeqSize},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "min(T,T//cmp_ratio+B)",
             compressSeqSize},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "min(T,T//cmp_ratio+B)", compressSeqSize},
            {"dCmpKv", context_->dCmpKv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "headDim", baseParams_.headDim},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "coff*cmp_ratio",
             coff_ * baseParams_.cmpRatio},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "headDim", baseParams_.headDim},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "coff*cmp_ratio", coff_ * baseParams_.cmpRatio},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "headDim", baseParams_.headDim},
        };
        if (CheckShapeList(opName_.c_str(), checks2D, sizeof(checks2D) / sizeof(checks2D[0])) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistencyLayoutBSH(const uint32_t compressSeqSize) const
{
    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3 &&
        context_->dCmpKv.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3 &&
        context_->softmaxScore.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_4 &&
        context_->kv.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_4) {
        const ShapeCheckItem checks3D[] = {
            {"dCmpKv", context_->dCmpKv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "ceil(S/cmp_ratio)", compressSeqSize},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "ceil(S/cmp_ratio)",
             compressSeqSize},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "ceil(S/cmp_ratio)", compressSeqSize},
            {"dCmpKv", context_->dCmpKv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize", baseParams_.batchSize},
            {"dCmpKv", context_->dCmpKv.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "headDim", baseParams_.headDim},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize",
             baseParams_.batchSize},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "coff*cmp_ratio",
             coff_ * baseParams_.cmpRatio},
            {"softmaxScore", context_->softmaxScore.shape, COMPRESSOR_GRAD_DIM_INDEX_3, "headDim", baseParams_.headDim},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize", baseParams_.batchSize},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "coff*cmp_ratio", coff_ * baseParams_.cmpRatio},
            {"kv", context_->kv.shape, COMPRESSOR_GRAD_DIM_INDEX_3, "headDim", baseParams_.headDim},
        };
        if (CheckShapeList(opName_.c_str(), checks3D, sizeof(checks3D) / sizeof(checks3D[0])) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistencyWeightGrad() const
{
    auto coffD = static_cast<uint64_t>(coff_) * baseParams_.headDim;
    // 输出维校验：反向输出必须与对应输入同形（与前向 compressor CheckShapeConsistency 的输出维校验口径一致）
    //   d_wkv / d_wgate : [coff*headDim, hiddenSize]
    const ShapeCheckItem weightGradChecks[] = {
        {D_WKV_NAME.c_str(), context_->dWkv.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "coff*headDim", coffD},
        {D_WKV_NAME.c_str(), context_->dWkv.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "hiddenSize", baseParams_.hiddenSize},
        {D_WGATE_NAME.c_str(), context_->dWgate.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "coff*headDim", coffD},
        {D_WGATE_NAME.c_str(), context_->dWgate.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "hiddenSize",
         baseParams_.hiddenSize},
    };
    if (CheckShapeList(opName_.c_str(), weightGradChecks, sizeof(weightGradChecks) / sizeof(weightGradChecks[0])) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckShapeConsistencyDataGrad() const
{
    auto coffD = static_cast<uint64_t>(coff_) * baseParams_.headDim;
    // d_ape 按 enable_ape 分类讨论：enable_ape=false 时算子跳过 dApe 计算（dApeOut 仍是必选输出，但内容无效，
    // 见 aclnnCompressorGrad.md 的 enableApe 说明），调用方可传占位 tensor，因此不校验其 shape；
    // enable_ape=true（缺省）时才会计算 dApe，要求 [cmp_ratio, coff*headDim]（见 infershape）。
    if (context_->hasApe) {
        const ShapeCheckItem dApeChecks[] = {
            {D_APE_NAME.c_str(), context_->dApe.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "cmp_ratio", baseParams_.cmpRatio},
            {D_APE_NAME.c_str(), context_->dApe.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "coff*headDim", coffD},
        };
        if (CheckShapeList(opName_.c_str(), dApeChecks, sizeof(dApeChecks) / sizeof(dApeChecks[0])) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_GRAD_DIM_NUM_3) {
        // BSH: d_x 同 x = [B, S, H]
        const ShapeCheckItem dxChecksBsh[] = {
            {D_X_NAME.c_str(), context_->dX.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "batchSize", baseParams_.batchSize},
            {D_X_NAME.c_str(), context_->dX.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "seqSize", baseParams_.seqSize},
            {D_X_NAME.c_str(), context_->dX.shape, COMPRESSOR_GRAD_DIM_INDEX_2, "hiddenSize", baseParams_.hiddenSize},
        };
        if (CheckShapeList(opName_.c_str(), dxChecksBsh, sizeof(dxChecksBsh) / sizeof(dxChecksBsh[0])) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else {
        // TH: d_x 同 x = [T, H]
        const ShapeCheckItem dxChecksTh[] = {
            {D_X_NAME.c_str(), context_->dX.shape, COMPRESSOR_GRAD_DIM_INDEX_0, "tokenSize", baseParams_.tokenSize},
            {D_X_NAME.c_str(), context_->dX.shape, COMPRESSOR_GRAD_DIM_INDEX_1, "hiddenSize", baseParams_.hiddenSize},
        };
        if (CheckShapeList(opName_.c_str(), dxChecksTh, sizeof(dxChecksTh) / sizeof(dxChecksTh[0])) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDtypeConsistencyX(const gert::CompileTimeTensorDesc* desc,
                                                                 const std::string& name) const
{
    const auto actualDtype = desc->GetDataType();
    OP_CHECK_IF(actualDtype != context_->dtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName_.c_str(), name, TypeUtils::DataTypeToSerialString(actualDtype),
                    "should be the same as x: " + TypeUtils::DataTypeToSerialString(context_->dtype)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDtypeConsistency() const
{
    if (CheckDtypeConsistencyX(context_->wkv.desc, WKV_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->wgate.desc, WGATE_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->dCmpKv.desc, D_CMP_KV_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->dX.desc, D_X_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->dWkv.desc, D_WKV_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->dWgate.desc, D_WGATE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckDimNumConsistency() const
{
    auto xDimNum = context_->x.shape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(xDimNum != context_->dX.shape->GetStorageShape().GetDimNum(),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName_.c_str(), "d_x", std::to_string(context_->dX.shape->GetStorageShape().GetDimNum()),
                    "dim num should be equal to x: " + std::to_string(xDimNum)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(xDimNum != context_->dCmpKv.shape->GetStorageShape().GetDimNum(),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName_.c_str(), "d_cmp_kv", std::to_string(context_->dCmpKv.shape->GetStorageShape().GetDimNum()),
                    "dim num should be equal to x: " + std::to_string(xDimNum)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(xDimNum != context_->softmaxScore.shape->GetStorageShape().GetDimNum() - 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName_.c_str(), "softmax_score",
                    std::to_string(context_->softmaxScore.shape->GetStorageShape().GetDimNum()),
                    "dim num should be x dim + 1: " + std::to_string(xDimNum + 1)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(xDimNum != context_->kv.shape->GetStorageShape().GetDimNum() - 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName_.c_str(), "kv", std::to_string(context_->kv.shape->GetStorageShape().GetDimNum()),
                    "dim num should be x dim + 1: " + std::to_string(xDimNum + 1)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckBlockDimConstrain() const
{
    uint32_t minBlockNum = baseParams_.headDim / D_BASE_SIZE; // D_BASE_SIZE is the largest dBaseSize
    OP_CHECK_IF(aicNum_ < minBlockNum,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), "aicNum", std::to_string(aicNum_),
                                                      "should not be less than " + std::to_string(minBlockNum)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckMultiParaConsistency() const
{
    if (CheckShapeConsistency() != ge::GRAPH_SUCCESS || CheckDtypeConsistency() != ge::GRAPH_SUCCESS ||
        CheckDimNumConsistency() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckSinglePara() const
{
    if (ge::GRAPH_SUCCESS != CheckSingleParaX() || ge::GRAPH_SUCCESS != CheckSingleParaWkv() ||
        ge::GRAPH_SUCCESS != CheckSingleParaWgate() || ge::GRAPH_SUCCESS != CheckSingleParaDCmpKv() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSoftmaxScore() || ge::GRAPH_SUCCESS != CheckSingleParaKV() ||
        ge::GRAPH_SUCCESS != CheckSingleParaCuSeqlens() || ge::GRAPH_SUCCESS != CheckSingleParaSeqused() ||
        ge::GRAPH_SUCCESS != CheckSingleParaStartPos() || ge::GRAPH_SUCCESS != CheckSingleParaDX() ||
        ge::GRAPH_SUCCESS != CheckSingleParaDWkv() || ge::GRAPH_SUCCESS != CheckSingleParaDWgate() ||
        ge::GRAPH_SUCCESS != CheckSingleParaDApe()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckRequiredInOutExistence() const
{
    const TensorCheckItem requiredTensors[] = {
        {"x", context_->x.desc, context_->x.shape},
        {"wkv", context_->wkv.desc, context_->wkv.shape},
        {"wgate", context_->wgate.desc, context_->wgate.shape},
        {"d_cmp_kv", context_->dCmpKv.desc, context_->dCmpKv.shape},
        {"softmax_score", context_->softmaxScore.desc, context_->softmaxScore.shape},
        {"kv", context_->kv.desc, context_->kv.shape},
        {"d_x", context_->dX.desc, context_->dX.shape},
        {"d_wkv", context_->dWkv.desc, context_->dWkv.shape},
        {"d_wgate", context_->dWgate.desc, context_->dWgate.shape},
        {"d_ape", context_->dApe.desc, context_->dApe.shape},
    };
    if (CheckTensorList(opName_.c_str(), requiredTensors, sizeof(requiredTensors) / sizeof(requiredTensors[0])) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // cuSeqlens 特殊校验：TH 布局必须非空，BSH 布局必须为空
    if (context_->layout == LayoutType::LAYOUT_TH) {
        OP_CHECK_IF(context_->cuSeqlens.desc == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "in TH layout, should not be nullptr"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(context_->cuSeqlens.shape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "in TH layout, should not be nullptr"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(
            context_->cuSeqlens.desc != nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens", "in BSH layout, must be nullptr"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            context_->cuSeqlens.shape != nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens", "in BSH layout, must be nullptr"),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckRequiredParaExistence() const
{
    if (CheckRequiredInOutExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::CheckEmptyTensor() const
{
    // CompressorGrad 不支持空 tensor：与正向不同（正向 x 支持 B/S/T=0 走 EMPTY_X 分支），
    // 反向无空 tensor 分支——所有输入/输出 shapeSize 必须 > 0，空则直接拦截
    struct EmptyTensorItem {
        std::string name;
        const gert::StorageShape* shape;
    };
    const EmptyTensorItem items[] = {
        {X_NAME, context_->x.shape},
        {WKV_NAME, context_->wkv.shape},
        {WGATE_NAME, context_->wgate.shape},
        {D_CMP_KV_NAME, context_->dCmpKv.shape},
        {SOFTMAX_SCORE_NAME, context_->softmaxScore.shape},
        {KV_NAME, context_->kv.shape},
        {D_X_NAME, context_->dX.shape},
        {D_WKV_NAME, context_->dWkv.shape},
        {D_WGATE_NAME, context_->dWgate.shape},
        {D_APE_NAME, context_->dApe.shape},
    };
    for (const auto& item : items) {
        OP_CHECK_IF(
            item.shape->GetStorageShape().GetShapeSize() == 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), item.name, "0",
                                                  item.name + " shape size is 0; empty tensors are not supported"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::SetTilingData()
{
    tilingData->batch_size = baseParams_.batchSize;
    tilingData->token_size = baseParams_.tokenSize;
    tilingData->seq_size = baseParams_.seqSize;
    tilingData->cmp_ratio = baseParams_.cmpRatio;
    tilingData->hidden_size = baseParams_.hiddenSize;
    tilingData->head_dim = baseParams_.headDim;
    // ── 核数（与 launch block_dim 一致；vec 每核 2 子核）──
    tilingData->cube_core_num = aicNum_;
    tilingData->core_num = aivNum_;
    // ── shape 派生 ──
    tilingData->total_head_dim = coff_ * baseParams_.headDim;
    tilingData->cmp_row_cnt = coff_ * baseParams_.cmpRatio;
    tilingData->cmp_size = coff_ * baseParams_.cmpRatio * baseParams_.headDim;
    if (context_->layout == LayoutType::LAYOUT_BSH) {
        tilingData->cmp_kv_batch_stride = Ops::Base::CeilDiv<uint64_t>(baseParams_.seqSize, baseParams_.cmpRatio);
        tilingData->x_rows = baseParams_.tokenSize;
        tilingData->cmp_kv_rows = baseParams_.batchSize * tilingData->cmp_kv_batch_stride;
    } else {
        // TH 压缩块按轮次全局连续编号，不存在每 batch 固定 stride：置 0，kernel 侧不使用该字段
        tilingData->cmp_kv_batch_stride = 0;
        tilingData->x_rows = baseParams_.tokenSize;
        tilingData->cmp_kv_rows = std::min<uint64_t>(
            baseParams_.tokenSize,
            static_cast<uint64_t>(baseParams_.tokenSize) / baseParams_.cmpRatio + baseParams_.batchSize);
    }
    // ── 分核派生 ──
    const bool khsSplit =
        isArch92_ && (coff_ == 1) && (baseParams_.cmpRatio == 2) && (baseParams_.headDim == D_BASE_SIZE * 4);
    tilingData->group_size = baseParams_.headDim / D_BASE_SIZE / (khsSplit ? 2 : 1);
    tilingData->group_num = aicNum_ / tilingData->group_size;
    tilingData->cube_m_base_size = M_BASE_SIZE * (COFF_MAX / coff_) / (khsSplit ? 2 : 1);
    // coff=1 时每 group 每轮只布置 2*dealScNum 块（保证子槽 dealScNum*cmpRatio <= 128，不超 L1/L0 物理行）
    tilingData->deal_sc_num = D_BASE_SIZE / baseParams_.cmpRatio;
    tilingData->group_deal_sc_num = tilingData->deal_sc_num * (COFF_MAX / coff_) / (khsSplit ? 2 : 1);
    tilingData->total_sc_num_per_round = tilingData->group_num * tilingData->group_deal_sc_num;
    // xArrangeGm 每 group 实际行数 = 数据行(gs 块 × cr) + coff=2 时 1 个 cr 头部（紧凑布局）
    tilingData->group_row_stride =
        tilingData->group_deal_sc_num * baseParams_.cmpRatio + (coff_ - 1) * baseParams_.cmpRatio;
    tilingData->db_row_cnt = tilingData->group_num * tilingData->group_row_stride;
    // ── 编译期派生（TilingKey 折叠值，与 kernel 内联算术恒等）──
    tilingData->coff_coef = COFF_MAX / coff_;
    tilingData->d_deal_size = D_BASE_SIZE / coff_;
    tilingData->m_deal_size = M_BASE_SIZE * coff_;
    // ── workspace 分区（FP32 元素数；ape/dW 单缓冲，dX/x/dXCache 双缓冲 dbRatio=2）──
    tilingData->dape_ws_size = tilingData->group_num * tilingData->cmp_size * tilingData->coff_coef;
    tilingData->d_x_ws_size =
        DB_RATIO * tilingData->cube_core_num * (M_BASE_SIZE * COFF_MAX / (khsSplit ? 2 : 1)) * baseParams_.hiddenSize;
    tilingData->d_w_weight_ws_size = tilingData->group_num * tilingData->total_head_dim * baseParams_.hiddenSize;
    tilingData->x_ws_size = DB_RATIO * tilingData->group_num * tilingData->group_row_stride * baseParams_.hiddenSize *
                            tilingData->group_size;
    tilingData->d_x_cache_ws_size = DB_RATIO * baseParams_.cmpRatio * baseParams_.hiddenSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorGradTilingImpl::RunBigKernelTiling()
{
    using StatusFunction = std::function<ge::graphStatus()>;
    std::vector<StatusFunction> requiredTilingFuncs{
        std::bind(&CompressorGradTilingImpl::GetNpuInfo, this),
        std::bind(&CompressorGradTilingImpl::CheckAttrs, this),
        std::bind(&CompressorGradTilingImpl::SetAttrInfo, this),
        std::bind(&CompressorGradTilingImpl::CheckRequiredParaExistence, this),
        std::bind(&CompressorGradTilingImpl::CheckEmptyTensor, this),
        std::bind(&CompressorGradTilingImpl::CheckSinglePara, this),
        std::bind(&CompressorGradTilingImpl::SetBaseInfo, this),
        std::bind(&CompressorGradTilingImpl::CheckMultiParaConsistency, this),
        std::bind(&CompressorGradTilingImpl::CheckBlockDimConstrain, this),
        std::bind(&CompressorGradTilingImpl::SetTilingData, this)};
    for (const auto& func : requiredTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    std::vector<StatusFunction> optionalTilingFuncs{std::bind(&CompressorGradTilingImpl::CalcWorkSpace, this),
                                                    std::bind(&CompressorGradTilingImpl::GenTilingKey, this)};
    for (const auto& func : optionalTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    context_->blockDim = aicNum_;

    OP_LOGI(opName_.c_str(), "run big kernel");

    return ge::GRAPH_SUCCESS;
}

CMP_GRAD_EXTERN_C ge::graphStatus TilingCompressorGradArch35(gert::TilingContext* context, const char* opName)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("CompressorGrad", "context", "is nullptr"),
                return ge::GRAPH_FAILED);

    OP_LOGI(opName, "getting tiling");

    CompressorGradContext compressorGradContext{};
    CompressorGradTilingImpl compressorGradTiling(&compressorGradContext, opName);
    if (compressorGradTiling.ConvertContext(*context) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(opName, "error occurred while converting tilingContext to tiling context");
        return ge::GRAPH_FAILED;
    }

    compressorGradTiling.tilingData = context->GetTilingData<CompressorGradTiling>();
    OP_CHECK_IF(compressorGradTiling.tilingData == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "tilingData", "is nullptr"), return ge::GRAPH_FAILED);
    // 使用SyncAll，需要设置为batchmode模式，所有核同时启动，否则多流方式下执行可能会卡死
    context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    if (compressorGradTiling.RunBigKernelTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(compressorGradContext.tilingKey);
    context->SetBlockDim(compressorGradContext.blockDim);
    OP_LOGI(opName, "block dim: %u.", compressorGradContext.blockDim);
    return ge::GRAPH_SUCCESS;
}

// tiling 注册见 compressor_grad_tiling_register.cpp（NpuArch 分发）
} // namespace optiling
#endif // COMPRESSOR_GRAD_HAS_ARCH35
