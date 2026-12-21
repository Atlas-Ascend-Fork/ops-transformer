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
 * \file kv_compress_epilog_tiling_arch35.cpp
 * \brief Architecture-specific tiling implementation for KvCompressEpilog (arch35)
 */

#include <cstdint>
#include <sstream>
#include "kv_compress_epilog_tiling_arch35.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;

namespace optiling {

template <typename T>
static inline T CeilDiv(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd)));
}

int64_t RoundUp(int64_t x, int64_t y)
{
    return CeilDiv(x, y) * y;
}

// HiF4 kernel 的 UB 占用（字节），与 kernel InitBuffer 逐项对应：
//   HIFP4_ONE_GROUP_UB_BYTES * alignGroupNum            —— 与 group 数成正比的部分（含紧凑 scale 暂存）
// + HIFP_QUE_DEPTH * 批内行数 * RoundUp(4*groupsPerRow, 32) —— 32B 行距的 scale 输出槽
// + RoundUp(批内行数 * slot 元素字节, 32)               —— 有效 slot 表（TBuf slotBuf_）
// + HIF4_SCALE_PACK_SLACK_BYTES                         —— 紧凑 scale 非对齐读的尾部预留
static int64_t Hif4UbBytesOf(int64_t rowUbCap, int64_t groupsPerRow, int64_t slotElementBytes)
{
    const int64_t alignGroupNum = RoundUp(rowUbCap, HIF4_GROUP_ALIGN);
    const int64_t rowCount = rowUbCap / groupsPerRow;
    const int64_t scaleRowBytes = groupsPerRow * HIF_GROUP_SCALE_BYTES;
    return HIFP4_ONE_GROUP_UB_BYTES * alignGroupNum +
           HIFP_QUE_DEPTH * rowCount * RoundUp(scaleRowBytes, HIF_SCALE_ROW_ALIGN) +
           RoundUp(rowCount * slotElementBytes, HIF_SCALE_ROW_ALIGN) + HIF4_SCALE_PACK_SLACK_BYTES;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        auto compileInfoPtr = context_->GetCompileInfo<KvCompressEpilogCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compileInfoPtr is null"),
                    return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetInputShapes()
{
    auto shapeX = context_->GetInputShape(X_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    auto shapeSlotMapping = context_->GetInputShape(SLOT_MAPPING_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeSlotMapping);
    auto xStorageShape = shapeX->GetStorageShape();
    auto slotMappingShape = shapeSlotMapping->GetStorageShape();
    uint32_t xDims = xStorageShape.GetDimNum();
    uint32_t slotMappingDims = slotMappingShape.GetDimNum();
    OP_CHECK_IF(xDims - 1 != slotMappingDims,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context_->GetNodeName(), "slot_mapping, x",
                    ("slot_mapping dim num is " + std::to_string(slotMappingDims) + " and x dim num is " +
                     std::to_string(xDims))
                        .c_str(),
                    "The shape dim of input slot_mapping must equal the shape dim of input x minus 1"),
                return ge::GRAPH_FAILED);
    int64_t bs = 1;
    for (uint32_t i = 0; i < slotMappingDims; i++) {
        int64_t temp = xStorageShape.GetDim(i);
        OP_CHECK_IF(
            temp != slotMappingShape.GetDim(i),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context_->GetNodeName(), "slot_mapping, x",
                ("shape " + Ops::Base::ToString(slotMappingShape) + " mismatches input x at dim " + std::to_string(i) +
                 " (" + std::to_string(slotMappingShape.GetDim(i)) + " vs " + std::to_string(temp) + ")")
                    .c_str(),
                "The shape of input slot_mapping must equal the leading dims of input x"),
            return ge::GRAPH_FAILED);
        bs *= temp;
    }
    d_ = xStorageShape.GetDim(xDims - 1);
    bs_ = bs;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetAttributes()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "get attrs nullptr"), return ge::GRAPH_FAILED);

    const int64_t* attrQuantGroupSize = attrs->GetAttrPointer<int64_t>(QUANT_GROUP_SIZE_ATTR_INDEX);
    if (attrQuantGroupSize != nullptr) {
        quantGroupSize_ = *attrQuantGroupSize;
    } else {
        quantGroupSize_ = DEFAULT_QUANT_GROUP_SIZE;
    }

    const int64_t* attrQuantMode = attrs->GetAttrPointer<int64_t>(QUANT_MODE_ATTR_INDEX);
    if (attrQuantMode != nullptr) {
        quantMode_ = *attrQuantMode;
    }
    // arch35 支持 quant_mode 0/1/2/3/4/5/6/7/8；其余取值（输入值）显式报错拦截
    OP_CHECK_IF(
        quantMode_ < QUANT_MODE_GROUP_QUANT_BF16 || quantMode_ > QUANT_MODE_ROW_FP8_E8M0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "quant_mode", std::to_string(quantMode_).c_str(),
                                              "The value of attribute quant_mode must be 0, 1, 2, 3, 4, 5, 6, 7 or 8"),
        return ge::GRAPH_FAILED);

    // mode2(rope hifloat8 + nope FLOAT4_E2M1) 仅支持 16/32/64 的 per-group 量化粒度
    OP_CHECK_IF(quantMode_ == QUANT_MODE_HIF8_FP4 && quantGroupSize_ != FP4_GROUP_SIZE_16 &&
                    quantGroupSize_ != FP4_GROUP_SIZE_32 && quantGroupSize_ != FP4_GROUP_SIZE_64,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "quant_group_size", std::to_string(quantGroupSize_).c_str(),
                    "The value of attribute quant_group_size must be 16, 32 or 64 when quant_mode is 2"),
                return ge::GRAPH_FAILED);

    // mode3(MXFP8) 仅支持 group=32；mode4(MXFP4 packed) 支持 16/32
    OP_CHECK_IF(quantMode_ == QUANT_MODE_MXFP8 && quantGroupSize_ != MXFP_GROUP_SIZE_32,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "quant_group_size", std::to_string(quantGroupSize_).c_str(),
                    "The value of attribute quant_group_size must be 32 when quant_mode is 3"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(quantMode_ == QUANT_MODE_MXFP4 && quantGroupSize_ != MXFP_GROUP_SIZE_16 &&
                    quantGroupSize_ != MXFP_GROUP_SIZE_32,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "quant_group_size", std::to_string(quantGroupSize_).c_str(),
                    "The value of attribute quant_group_size must be 16 or 32 when quant_mode is 4"),
                return ge::GRAPH_FAILED);

    // mode5(HiF4) 尾轴模板固定 64 元素/group
    OP_CHECK_IF(quantMode_ == QUANT_MODE_HIF4 && quantGroupSize_ != HIF_GROUP_ELE_NUM,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "quant_group_size", std::to_string(quantGroupSize_).c_str(),
                    "The value of attribute quant_group_size must be 64 when quant_mode is 5"),
                return ge::GRAPH_FAILED);

    const bool* attrRoundScale = attrs->GetAttrPointer<bool>(ROUND_SCALE_ATTR_INDEX);
    if (attrRoundScale != nullptr) {
        roundScale_ = *attrRoundScale ? 1 : 0;
    }

    auto scaleAttr = attrs->GetAttrPointer<float>(SCALE_ATTR_INDEX);
    scalesAttr_ = scaleAttr == nullptr ? 1.0f : *scaleAttr;

    // mode3/4/5: x_scale 为保留参数，必须为 1.0
    OP_CHECK_IF(
        (IsMxfpMode() || IsHif4Mode()) && scalesAttr_ != 1.0f,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x_scale", std::to_string(scalesAttr_).c_str(),
                                              "The value of attribute x_scale must be 1.0f when quant_mode is 3/4/5"),
        return ge::GRAPH_FAILED);

    if (IsFullRowFpE8m0()) {
        const bool validGroup =
            quantGroupSize_ == MXFP_GROUP_SIZE_32 ||
            (quantMode_ == QUANT_MODE_ROW_FP8_E8M0 && quantGroupSize_ == ROW_FP_E8M0_GROUP_SIZE_128);
        OP_CHECK_IF(
            !validGroup,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeName(), "quant_group_size", std::to_string(quantGroupSize_),
                quantMode_ == QUANT_MODE_ROW_FP4_E8M0 ? "quant_mode 7 requires 32" : "quant_mode 8 requires 32 or 128"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(!roundScale_,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "round_scale", "false",
                                                          "round_scale must be true for quant_mode 7/8"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            scalesAttr_ != 1.0f,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x_scale", std::to_string(scalesAttr_),
                                                  "x_scale must be 1.0 for quant_mode 7/8"),
            return ge::GRAPH_FAILED);
    }

    OP_LOGI(context_->GetNodeName(), "quant_group_size: %ld quantMode_: %ld roundScale_: %ld x_scale: %f",
            quantGroupSize_, quantMode_, roundScale_, scalesAttr_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetDtypeInfo()
{
    auto xDesc = context_->GetInputDesc(X_INPUT_INDEX);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context_->GetNodeName(), "get x desc nullptr"), return ge::GRAPH_FAILED);
    xDtype_ = xDesc->GetDataType();

    OP_CHECK_IF(
        xDtype_ != ge::DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(xDtype_).c_str(),
                                              "The dtype of input x must be BFLOAT16"),
        return ge::GRAPH_FAILED);

    auto slotMappingDesc = context_->GetInputDesc(SLOT_MAPPING_INDEX);
    OP_CHECK_IF(slotMappingDesc == nullptr, OP_LOGE(context_->GetNodeName(), "get slot_mapping desc nullptr"),
                return ge::GRAPH_FAILED);
    slotMappingDtype_ = slotMappingDesc->GetDataType();

    OP_CHECK_IF((slotMappingDtype_ != ge::DT_INT32 && slotMappingDtype_ != ge::DT_INT64),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "slot_mapping",
                                                      Ops::Base::ToString(slotMappingDtype_).c_str(),
                                                      "The dtype of input slot_mapping must be INT32 or INT64"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::ValidateShapes()
{
    OP_CHECK_IF(bs_ <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(bs_).c_str(),
                                                      "The first dimension of input x must be positive"),
                return ge::GRAPH_FAILED);

    if (IsMxfpMode()) {
        // mode3/4：全行量化，d ∈ (0, 8192] 且 d % quant_group_size == 0 且 d % 128 == 0（无 rope/nope 拆分）
        OP_CHECK_IF(d_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must be positive"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ > MXFP_D_LENGTH_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must not exceed 8192"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            d_ % quantGroupSize_ != 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeName(), "quant_group_size",
                ("d is " + std::to_string(d_) + " and quant_group_size is " + std::to_string(quantGroupSize_)).c_str(),
                "The value of attribute quant_group_size must divide the last dim of input x when quant_mode is 3/4"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ % MXFP_D_LENGTH_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "d should be a multiple of 128 when quant_mode is 3/4"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    if (IsHif4Mode()) {
        // mode5：全行量化，d ∈ (0, 8192] 且 d % 64 == 0（尾轴模板以 64 元素（128B bf16）为组粒度）
        OP_CHECK_IF(d_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must be positive"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ > MXFP_D_LENGTH_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must not exceed 8192"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ % HIF_GROUP_ELE_NUM != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "d should be a multiple of 64 when quant_mode is 5"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    if (IsHif8Mode()) {
        // mode6：全行量化，d ∈ (0, 8192]
        OP_CHECK_IF(d_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must be positive"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ > MXFP_D_LENGTH_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                          "input x tail dimension must not exceed 8192"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    if (IsFullRowFpE8m0()) {
        return ValidateRowFpE8m0Shapes();
    }

    OP_CHECK_IF(d_ <= SLICE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                      "The last dim of input x must be greater than 64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(d_ > D_LENGTH_FULL_LOAD,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                      "The last dim of input x must be less than or equal to 8192"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(d_ % SLICE_SIZE != 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(d_).c_str(),
                                                      "The last dim of input x must be 64-aligned"),
                return ge::GRAPH_FAILED);

    // mode2: nope 段长度(d-64)必须能被 per-group 量化粒度整除
    OP_CHECK_IF(
        quantMode_ == QUANT_MODE_HIF8_FP4 && (d_ - SLICE_SIZE) % quantGroupSize_ != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "quant_group_size",
            ("d is " + std::to_string(d_) + " and quant_group_size is " + std::to_string(quantGroupSize_)).c_str(),
            "The value of attribute quant_group_size must divide (d - 64) when quant_mode is 2"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::ValidateDtypes()
{
    if (IsMxfpMode() || IsHif4Mode() || IsHif8Mode()) {
        auto cacheDesc = context_->GetInputDesc(KV_COMPRESS_CACHE_INPUT_INDEX);
        OP_CHECK_IF(cacheDesc == nullptr, OP_LOGE(context_->GetNodeName(), "get cache desc nullptr"),
                    return ge::GRAPH_FAILED);
        const ge::DataType cacheDtype = cacheDesc->GetDataType();
        const bool validMxFp8Dtype = cacheDtype == ge::DT_FLOAT8_E4M3FN || cacheDtype == ge::DT_FLOAT8_E5M2;
        OP_CHECK_IF(
            (quantMode_ == QUANT_MODE_MXFP8 && !validMxFp8Dtype) ||
                ((quantMode_ == QUANT_MODE_MXFP4 || quantMode_ == QUANT_MODE_HIF4 || quantMode_ == QUANT_MODE_HIF8) &&
                 cacheDtype != ge::DT_UINT8),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeName(), "cache", Ops::Base::ToString(cacheDtype).c_str(),
                "The dtype of input cache must be FLOAT8_E4M3FN or FLOAT8_E5M2 when quant_mode is 3, and UINT8 "
                "when quant_mode is 4, 5 or 6"),
            return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    if (IsFullRowFpE8m0()) {
        const auto* cacheDesc = context_->GetInputDesc(KV_COMPRESS_CACHE_INPUT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, cacheDesc);
        const ge::DataType cacheDtype = cacheDesc->GetDataType();
        const bool validFp8Dtype = cacheDtype == ge::DT_FLOAT8_E4M3FN || cacheDtype == ge::DT_FLOAT8_E5M2;
        OP_CHECK_IF((quantMode_ == QUANT_MODE_ROW_FP4_E8M0 && cacheDtype != ge::DT_UINT8) ||
                        (quantMode_ == QUANT_MODE_ROW_FP8_E8M0 && !validFp8Dtype),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        context_->GetNodeName(), "cache", Ops::Base::ToString(cacheDtype).c_str(),
                        "The dtype of input cache must be UINT8 for quant_mode 7 and FLOAT8_E4M3FN or FLOAT8_E5M2 for "
                        "quant_mode 8"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    // legacy mode 0/1/2：保持原有 output dtype 校验，不新增 legacy 约束
    auto kvCacheOutputDesc = context_->GetOutputDesc(KV_COMPRESS_CACHE_OUTPUT_INDEX);
    OP_CHECK_IF(kvCacheOutputDesc == nullptr, OP_LOGE(context_->GetNodeName(), "get output desc nullptr"),
                return ge::GRAPH_FAILED);
    const ge::DataType outputDtype = kvCacheOutputDesc->GetDataType();
    OP_CHECK_IF((outputDtype != ge::DT_UINT8),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "cache",
                                                      Ops::Base::ToString(outputDtype).c_str(),
                                                      "The dtype of output cache must be UINT8"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool KvCompressEpilogTilingArch35::GetCacheViewLayout(size_t inputIdx, int64_t& blockSize, int64_t& rowStride,
                                                      int64_t& blockStride)
{
    if (!context_->InputIsView(inputIdx)) {
        return false;
    }
    auto* inputStride = context_->GetInputStride(inputIdx);
    if (inputStride == nullptr || inputStride->GetDimNum() != CACHE_VIEW_DIM_NUM) {
        return false;
    }
    auto* inputShape = context_->GetInputShape(inputIdx);
    if (inputShape == nullptr) {
        return false;
    }
    const auto& viewShape = inputShape->GetShape();
    if (viewShape.GetDimNum() != CACHE_VIEW_DIM_NUM) {
        return false;
    }
    // [blockNum, blockSize, 1, headDim]
    blockSize = viewShape.GetDim(CACHE_BLOCKSIZE_DIM);
    rowStride = inputStride->GetStride(CACHE_BLOCKSIZE_DIM);
    blockStride = inputStride->GetStride(CACHE_BLOCKNUM_DIM);
    if (blockSize <= 0 || rowStride <= 0 || blockStride <= 0) {
        return false;
    }
    const int64_t storageElems = inputShape->GetStorageShape().GetShapeSize();
    if (storageElems > 0 && (blockStride > storageElems || rowStride > storageElems || blockSize > storageElems)) {
        return false;
    }
    return true;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetKvCacheLayout()
{
    auto cacheShapePtr = context_->GetInputShape(KV_COMPRESS_CACHE_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, cacheShapePtr);
    const auto& cacheLogicalShape = cacheShapePtr->GetShape();
    OP_CHECK_IF(cacheLogicalShape.GetDimNum() != CACHE_VIEW_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "cache", std::to_string(cacheLogicalShape.GetDimNum()).c_str(),
                    "The shape dim of input cache must be exactly 4 with shape [blockNum, blockSize, 1, headDim]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheLogicalShape.GetDim(CACHE_ONE_DIM) != CACHE_ONE_DIM_VALUE,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "cache", Ops::Base::ToString(cacheLogicalShape).c_str(),
                    "The dim 2 (second-to-last) of input cache must be 1, i.e. one compressed vector per token"),
                return ge::GRAPH_FAILED);

    const auto& cacheStorage = cacheShapePtr->GetStorageShape();
    int64_t cacheLastDim = cacheStorage.GetDim(cacheStorage.GetDimNum() - 1);
    kvCacheRowStride_ = cacheLastDim;
    kvCacheBlockSize_ = 1;
    kvCacheBlockStride_ = cacheLastDim;

    int64_t viewBlockSize = 0;
    int64_t viewRowStride = 0;
    int64_t viewBlockStride = 0;
    if (GetCacheViewLayout(KV_COMPRESS_CACHE_INPUT_INDEX, viewBlockSize, viewRowStride, viewBlockStride)) {
        kvCacheBlockSize_ = viewBlockSize;
        kvCacheRowStride_ = viewRowStride;
        kvCacheBlockStride_ = viewBlockStride;
    }

    int64_t contiguousBlockStride = kvCacheBlockSize_ * kvCacheRowStride_;
    OP_CHECK_IF(kvCacheBlockStride_ < contiguousBlockStride,
                OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache",
                                           ("block_stride is " + std::to_string(kvCacheBlockStride_) +
                                            " with blockSize=" + std::to_string(kvCacheBlockSize_) +
                                            " and headDim=" + std::to_string(kvCacheRowStride_))
                                               .c_str(),
                                           ("block_stride must be greater than or equal to blockSize * headDim = " +
                                            std::to_string(contiguousBlockStride))
                                               .c_str()),
                return ge::GRAPH_FAILED);

    OP_LOGI(context_->GetNodeName(),
            "kvCacheLayout: blockSize=%ld rowStride(headDim)=%ld blockStride=%ld kvCacheCol=%ld", kvCacheBlockSize_,
            kvCacheRowStride_, kvCacheBlockStride_, kvCacheCol_);
    return ge::GRAPH_SUCCESS;
}

bool KvCompressEpilogTilingArch35::IsMxfpMode() const
{
    return quantMode_ == QUANT_MODE_MXFP8 || quantMode_ == QUANT_MODE_MXFP4;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetMxfpCacheLayout()
{
    auto cacheShapePtr = context_->GetInputShape(KV_COMPRESS_CACHE_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, cacheShapePtr);
    // 布局推导使用逻辑 shape：aclnn/l0 执行链路下 storage shape 为展平形态（rank 1），
    // 仅 logical shape 保留原始维度（与 legacy GetKvCacheLayout 的取法一致，全链路稳健）。
    const auto& cacheLogical = cacheShapePtr->GetShape();
    const int64_t cacheRank = static_cast<int64_t>(cacheLogical.GetDimNum());
    OP_CHECK_IF(cacheRank != MXFP_CACHE_RANK_2D && cacheRank != MXFP_CACHE_RANK_4D,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "cache", std::to_string(cacheRank).c_str(),
                    "The shape dim of input cache must be 2 or 4 when quant_mode is 3/4/5/6"),
                return ge::GRAPH_FAILED);

    if (cacheRank == MXFP_CACHE_RANK_2D) {
        // layout1 平铺：cache [N, kvCacheCol]，slot 即行号，行落点 slot * kvCacheRowStride
        layout_ = MXFP_LAYOUT_1;
        cacheRows_ = cacheLogical.GetDim(0);
        kvCacheRowStride_ = cacheLogical.GetDim(1);
        kvCacheBlockSize_ = 1;
        layout2CacheCol_ = 0; // 仅 layout2 使用
        if (context_->InputIsView(KV_COMPRESS_CACHE_INPUT_INDEX)) {
            // 2D view：物理行步长从 view stride(0) 派生
            auto* inputStride = context_->GetInputStride(KV_COMPRESS_CACHE_INPUT_INDEX);
            if (inputStride != nullptr && inputStride->GetDimNum() == MXFP_CACHE_RANK_2D &&
                inputStride->GetStride(0) > 0) {
                kvCacheRowStride_ = inputStride->GetStride(0);
            }
        }
        // blockSize==1 退化语义：块步长恒等于派生后的行步长（须在 view 派生之后赋值，
        // 保证非连续 view 下 kvCacheBlockStride 与 kvCacheRowStride 一致，不留过期逻辑列宽）
        kvCacheBlockStride_ = kvCacheRowStride_;
    } else {
        // layout2 分页：cache [blockNum, blockSize, 1, cacheCol]，token 交错 bundle 落点为
        //     block * kvCacheBlockStride + pos * layout2TokenBundleSize
        layout_ = MXFP_LAYOUT_2;
        const int64_t blockNum = cacheLogical.GetDim(0);
        kvCacheBlockSize_ = cacheLogical.GetDim(1);
        OP_CHECK_IF(cacheLogical.GetDim(2) != CACHE_ONE_DIM_VALUE,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context_->GetNodeName(), "cache", Ops::Base::ToString(cacheLogical).c_str(),
                        "The dim 2 (second-to-last) of input cache must be 1 when the cache is 4D"),
                    return ge::GRAPH_FAILED);
        kvCacheRowStride_ = cacheLogical.GetDim(MXFP_LAYOUT2_CACHE_COL_DIM);
        layout2CacheCol_ = kvCacheRowStride_;
        cacheRows_ = blockNum * kvCacheBlockSize_;
        kvCacheBlockStride_ = kvCacheBlockSize_ * kvCacheRowStride_; // 连续回退值
        int64_t viewBlockSize = 0;
        int64_t viewRowStride = 0;
        int64_t viewBlockStride = 0;
        if (GetCacheViewLayout(KV_COMPRESS_CACHE_INPUT_INDEX, viewBlockSize, viewRowStride, viewBlockStride)) {
            // 物理 block 步长从 cache descriptor 的 view stride(0) 派生（替代 v2 的 block_stride attr）
            kvCacheBlockStride_ = viewBlockStride;
        }
    }

    OP_CHECK_IF(cacheRows_ <= 0 || kvCacheRowStride_ <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "cache",
                                                      ("cacheRows is " + std::to_string(cacheRows_) +
                                                       " and rowStride is " + std::to_string(kvCacheRowStride_))
                                                          .c_str(),
                                                      "The dims of input cache must be positive"),
                return ge::GRAPH_FAILED);

    OP_LOGI(context_->GetNodeName(),
            "mxfpCacheLayout: layout=%ld cacheRows=%ld rowStride=%ld blockSize=%ld blockStride=%ld", layout_,
            cacheRows_, kvCacheRowStride_, kvCacheBlockSize_, kvCacheBlockStride_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::DoMxfpTiling()
{
    if (GetMxfpCacheLayout() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 行格式参数（全行量化，无 rope/nope 拆分）：
    //   layout1 行布局 [dataCol 数据][scaleCol 个 bf16 scale]，无 pad
    //   layout2 每 token 交错 bundle [dataCol 数据 | scaleBytes scale]
    const int64_t bf16Bytes = 2;
    scaleCol_ = d_ / quantGroupSize_;
    dataCol_ = quantMode_ == QUANT_MODE_MXFP8 ? d_ : d_ / 2;
    const int64_t concatCol = dataCol_ + scaleCol_ * bf16Bytes;
    kvCacheCol_ = concatCol;
    const int64_t padCol = 0;
    scaleBytes_ = scaleCol_ * bf16Bytes;
    layout2TokenBundleSize_ = dataCol_ + scaleBytes_;

    if (layout_ == MXFP_LAYOUT_2) {
        OP_CHECK_IF(kvCacheRowStride_ < layout2TokenBundleSize_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row stride is " + std::to_string(kvCacheRowStride_) +
                         " and the per-token bundle size is " + std::to_string(layout2TokenBundleSize_))
                            .c_str(),
                        "The row stride (headDim) of input cache must be greater than or equal to the per-token "
                        "bundle size"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kvCacheBlockStride_ < kvCacheBlockSize_ * kvCacheRowStride_,
                    OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache",
                                               ("block_stride is " + std::to_string(kvCacheBlockStride_) +
                                                " with blockSize=" + std::to_string(kvCacheBlockSize_) +
                                                " and headDim=" + std::to_string(kvCacheRowStride_))
                                                   .c_str(),
                                               ("block_stride must be greater than or equal to blockSize * headDim = " +
                                                std::to_string(kvCacheBlockSize_ * kvCacheRowStride_))
                                                   .c_str()),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(kvCacheRowStride_ < kvCacheCol_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row width is " + std::to_string(kvCacheRowStride_) +
                         " and the required per-token length kvCacheCol is " + std::to_string(kvCacheCol_))
                            .c_str(),
                        "The row width (headDim) of input cache must be greater than or equal to kvCacheCol"),
                    return ge::GRAPH_FAILED);
    }

    // 行切分与 rowFactor 线性扫描（v2 调优策略：逐候选对 UB 五项预算做线性扫描）
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_));
    rowOfTailBlock_ = bs_ - (usedCoreNums_ - 1) * rowOfFormerBlock_;

    const int64_t groupCount = d_ / quantGroupSize_;
    const int64_t scratchRowBytes = quantMode_ == QUANT_MODE_MXFP8 ?
                                        RoundUp(groupCount * static_cast<int64_t>(sizeof(float)), BLOCK_SIZE) :
                                        RoundUp(groupCount * static_cast<int64_t>(sizeof(uint16_t)), BLOCK_SIZE);
    const int64_t slotElementBytes = slotMappingDtype_ == ge::DT_INT64 ? sizeof(int64_t) : sizeof(int32_t);
    int64_t rowFactor = 0;
    for (int64_t candidate = 1; candidate <= rowOfFormerBlock_; ++candidate) {
        const int64_t xBytes = candidate * RoundUp(d_, MXFP_X_BUFFER_ALIGN) * MXFP_X_ELEMENT_BYTES * MXFP_DOUBLE_BUFFER;
        const int64_t yBytes = candidate * RoundUp(kvCacheCol_, BLOCK_SIZE) * MXFP_DOUBLE_BUFFER;
        const int64_t scratchBytes = candidate * scratchRowBytes;
        const int64_t indexBytes = RoundUp(candidate * slotElementBytes, BLOCK_SIZE);
        if (xBytes + yBytes + scratchBytes + indexBytes > static_cast<int64_t>(ubSize_)) {
            break;
        }
        rowFactor = candidate;
    }
    OP_CHECK_IF(rowFactor == 0,
                OP_LOGE(context_->GetNodeName(), "UB is insufficient for one row, ubSize=%lu, d=%ld, cacheCol=%ld",
                        ubSize_, d_, kvCacheCol_),
                return ge::GRAPH_FAILED);
    rowFactor_ = rowFactor;

    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;

    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_kvCacheCol(kvCacheCol_);
    tilingData_.set_kvCacheRowStride(kvCacheRowStride_);
    tilingData_.set_kvCacheBlockSize(kvCacheBlockSize_);
    tilingData_.set_kvCacheBlockStride(kvCacheBlockStride_);
    tilingData_.set_scaleCol(scaleCol_);
    tilingData_.set_concatCol(concatCol);
    tilingData_.set_quantMode(quantMode_);
    tilingData_.set_roundScale(roundScale_);
    tilingData_.set_perGroupSize(quantGroupSize_);
    tilingData_.set_padCol(padCol);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_scalesAttr(scalesAttr_);
    tilingData_.set_layout(layout_);
    tilingData_.set_cacheRows(cacheRows_);
    tilingData_.set_dataCol(dataCol_);
    tilingData_.set_scaleBytes(scaleBytes_);
    tilingData_.set_layout2TokenBundleSize(layout2TokenBundleSize_);
    tilingData_.set_layout2CacheCol(layout2CacheCol_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::DoOpTiling()
{
    if (IsHif4Mode()) {
        return DoHif4Tiling();
    }
    if (IsHif8Mode()) {
        return DoHif8Tiling();
    }
    if (IsMxfpMode()) {
        return DoMxfpTiling();
    }
    if (IsFullRowFpE8m0()) {
        return DoFullRowFpE8m0Tiling();
    }

    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_));
    rowOfTailBlock_ = bs_ - (usedCoreNums_ - 1) * rowOfFormerBlock_;

    int64_t concatCol;
    int64_t padCol;
    if (quantMode_ == QUANT_MODE_HIF8_FP4) {
        // mode2 行布局: [rope hifloat8 64B][nope FLOAT4_E2M1 (d-64)/2 B][nope bf16 scale nGroup*2 B][pad]
        scaleCol_ = (d_ - SLICE_SIZE) / quantGroupSize_; // nGroup, (d-64)%G==0 已在 ValidateShapes 校验
        concatCol = ROPE_HIF8_BYTES + (d_ - SLICE_SIZE) / 2 + scaleCol_ * FP4_SCALE_BYTES;
    } else {
        // mode0/1 行布局: [rope bf16 128B][nope fp8 (d-64)B][scale]
        scaleCol_ = CeilDiv(d_ - 64, static_cast<int64_t>(64));
        int64_t scaleBytes = 1;
        if (quantMode_ == QUANT_MODE_GROUP_QUANT_BF16) {
            scaleBytes = 2;
        }
        concatCol = d_ - SLICE_SIZE + SLICE_SIZE * 2 + scaleCol_ * scaleBytes;
    }
    if (quantMode_ == QUANT_MODE_GROUP_QUANT_E8M0) {
        kvCacheCol_ = concatCol;
    } else {
        kvCacheCol_ = RoundUp(concatCol, BLOCK_SIZE);
    }
    padCol = kvCacheCol_ - concatCol;

    if (GetKvCacheLayout() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(kvCacheCol_ > kvCacheRowStride_,
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    context_->GetNodeName(), "cache",
                    ("cache headDim (row stride) is " + std::to_string(kvCacheRowStride_) +
                     " and the padded length kvCacheCol is " + std::to_string(kvCacheCol_))
                        .c_str(),
                    "The headDim (row stride) of input cache must be greater than or equal to the padded "
                    "per-token length kvCacheCol"),
                return ge::GRAPH_FAILED);

    int64_t rowOnceLoop = std::min(rowOfFormerBlock_, MIN_ROW_PER_CORE);

    int64_t scratchRowBytes = 0;
    if (quantMode_ == QUANT_MODE_HIF8_FP4) {
        int64_t numChunks = (d_ - SLICE_SIZE) / SLICE_SIZE; // (d-64)/64
        scratchRowBytes = numChunks * FP4_SCRATCH_SLOTS_PER_CHUNK * FP4_SCALE_BYTES;
    }

    rowFactor_ = rowOnceLoop;
    // d全载,通过二分查找尝试搬入更多的bs
    int64_t lo = rowOnceLoop;
    int64_t hi = rowOfFormerBlock_;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        int64_t xSize = mid * RoundUp(d_, X_BUFFER_ALIGN) * X_ELEMENT_BYTES * DOUBLE_BUFFER;
        int64_t ySize = mid * RoundUp(kvCacheCol_, BLOCK_SIZE) * DOUBLE_BUFFER;
        int64_t tmpBufferSize = RoundUp(mid, TMP_BUFFER_ALIGN) * TMP_BUFFER_ELEMENT_BYTES;
        int64_t scratchSize = mid * scratchRowBytes;
        int64_t totalSize = xSize + ySize + tmpBufferSize + scratchSize;
        if (totalSize <= static_cast<int64_t>(ubSize_)) {
            rowFactor_ = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }

    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;

    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_kvCacheCol(kvCacheCol_);
    tilingData_.set_kvCacheRowStride(kvCacheRowStride_);
    tilingData_.set_kvCacheBlockSize(kvCacheBlockSize_);
    tilingData_.set_kvCacheBlockStride(kvCacheBlockStride_);
    tilingData_.set_xRowStride(0); // arch22 专用字段, arch35 不使用置 0
    tilingData_.set_scaleCol(scaleCol_);
    tilingData_.set_concatCol(concatCol);
    tilingData_.set_quantMode(quantMode_);
    tilingData_.set_roundScale(roundScale_);
    tilingData_.set_perGroupSize(quantGroupSize_);
    tilingData_.set_padCol(padCol);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_scalesAttr(scalesAttr_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::PostTiling()
{
    // Set block dimension (number of AI cores to use)
    context_->SetBlockDim(usedCoreNums_);

    // Set tiling key for kernel dispatch
    context_->SetTilingKey(GetTilingKey());

    // Set workspace size（全部模式 0，与仓内 29f3b8185 整改后的存量行为一致；
    // 实测 aclnn 两阶段调用在 tiling 正常时 workspace=0 可正常执行）
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(context_->GetNodeName(), "get workspaces nullptr"),
                return ge::GRAPH_FAILED);
    workspaces[0] = DEFAULT_WORKSPACE_SIZE;

    // Save tiling data to buffer
    OP_CHECK_IF(context_->GetRawTilingData() == nullptr, OP_LOGE(context_->GetNodeName(), "get tilingdata nullptr"),
                return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    // Log tiling information
    DumpTilingInfo();

    return ge::GRAPH_SUCCESS;
}

void KvCompressEpilogTilingArch35::DumpTilingInfo()
{
    std::ostringstream info;
    info << "bs: " << tilingData_.get_bs();
    info << ", d: " << tilingData_.get_d();
    info << ", kvCacheCol: " << tilingData_.get_kvCacheCol();
    info << ", kvCacheRowStride: " << tilingData_.get_kvCacheRowStride();
    info << ", kvCacheBlockSize: " << tilingData_.get_kvCacheBlockSize();
    info << ", kvCacheBlockStride: " << tilingData_.get_kvCacheBlockStride();
    info << ", scaleCol: " << tilingData_.get_scaleCol();
    info << ", concatCol: " << tilingData_.get_concatCol();
    info << ", quantMode: " << tilingData_.get_quantMode();
    info << ", roundScale: " << tilingData_.get_roundScale();
    info << ", padCol: " << tilingData_.get_padCol();
    info << ", rowOfFormerBlock: " << tilingData_.get_rowOfFormerBlock();
    info << ", rowOfTailBlock: " << tilingData_.get_rowOfTailBlock();
    info << ", rowLoopOfFormerBlock: " << tilingData_.get_rowLoopOfFormerBlock();
    info << ", rowLoopOfTailBlock: " << tilingData_.get_rowLoopOfTailBlock();
    info << ", rowFactor: " << tilingData_.get_rowFactor();
    info << ", tailRowFactorOfFormerBlock: " << tilingData_.get_tailRowFactorOfFormerBlock();
    info << ", tailRowFactorOfTailBlock: " << tilingData_.get_tailRowFactorOfTailBlock();
    if (tilingData_.get_quantMode() == QUANT_MODE_MXFP8 || tilingData_.get_quantMode() == QUANT_MODE_MXFP4 ||
        tilingData_.get_quantMode() == QUANT_MODE_HIF4 || tilingData_.get_quantMode() == QUANT_MODE_HIF8) {
        info << ", layout: " << tilingData_.get_layout();
        info << ", cacheRows: " << tilingData_.get_cacheRows();
        info << ", dataCol: " << tilingData_.get_dataCol();
        info << ", scaleBytes: " << tilingData_.get_scaleBytes();
        info << ", layout2TokenBundleSize: " << tilingData_.get_layout2TokenBundleSize();
        info << ", layout2CacheCol: " << tilingData_.get_layout2CacheCol();
    }
    if (tilingData_.get_quantMode() == QUANT_MODE_HIF4) {
        info << ", alignGroupNum: " << tilingData_.get_alignGroupNum();
    }

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t KvCompressEpilogTilingArch35::GetMxfpTilingKey() const
{
    // 编译期分发：百位区分布局（20xx=layout1 2D，21xx=layout2 4D），个位区分量化族
    // （0=MXFP8-g32，1=MXFP4-g32，2=MXFP4-g16）
    if (quantMode_ == QUANT_MODE_MXFP8) {
        return layout_ == MXFP_LAYOUT_2 ? 2100UL : 2000UL;
    }
    if (quantGroupSize_ == MXFP_GROUP_SIZE_16) {
        return layout_ == MXFP_LAYOUT_2 ? 2102UL : 2002UL;
    }
    return layout_ == MXFP_LAYOUT_2 ? 2101UL : 2001UL;
}

uint64_t KvCompressEpilogTilingArch35::GetTilingKey() const
{
    if (IsMxfpMode()) {
        return GetMxfpTilingKey();
    }
    if (IsHif4Mode()) {
        return GetHif4TilingKey();
    }
    if (IsHif8Mode()) {
        return GetHif8TilingKey();
    }
    if (IsFullRowFpE8m0()) {
        const uint64_t base = quantMode_ == QUANT_MODE_ROW_FP4_E8M0 ? 2003UL : 2004UL;
        return layout_ == MXFP_LAYOUT_2 ? base + 100 : base;
    }
    // legacy mode 0/1/2 单一 tiling key; kernel 内按 tilingData->quantMode 运行时分支量化路径
    return 0UL;
}

bool KvCompressEpilogTilingArch35::IsHif4Mode() const
{
    return quantMode_ == QUANT_MODE_HIF4;
}

bool KvCompressEpilogTilingArch35::IsHif4SupportedSoc() const
{
    // hif4 指令仅 9201/9202 芯片支持，与 kernel 侧 __NPU_ARCH__ 宏裁剪一致；
    // host 侧先行拦截，避免把 kernel 中不存在的 TilingKey(3000/3100) 下发给其他芯片
    // 造成静默空跑。拿不到平台信息（单测桩场景）时不门控，由 kernel 侧宏裁剪兜底。
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return true;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const NpuArch curArch = ascendcPlatform.GetCurNpuArch();
    return curArch == NpuArch::DAV_9201 || curArch == NpuArch::DAV_9202;
}

ge::graphStatus KvCompressEpilogTilingArch35::DoHif4Tiling()
{
    OP_CHECK_IF(!IsHif4SupportedSoc(),
                OP_LOGE(context_->GetNodeName(), "quant_mode==5 (hif4) is only supported on 9201/9202 chips"),
                return ge::GRAPH_FAILED);

    // cache 布局推导与 mode3/4 完全同构（2D → layout1 / 4D → layout2），直接复用
    if (GetMxfpCacheLayout() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 行格式参数（全行量化，无 rope/nope 拆分）：
    //   行布局 [data d/2 字节][scale (d/64)*4 字节]，行内紧排，无 pad
    //   dataCol = d/2（fp4 两元素一字节）；scaleBytes = scaleCol*4（每 group 一个 fp32 scale 槽位）
    scaleCol_ = d_ / HIF_GROUP_ELE_NUM;
    dataCol_ = d_ / 2;
    scaleBytes_ = scaleCol_ * HIF_GROUP_SCALE_BYTES;
    const int64_t concatCol = dataCol_ + scaleBytes_;
    kvCacheCol_ = concatCol;
    const int64_t padCol = 0;
    layout2TokenBundleSize_ = dataCol_ + scaleBytes_;

    if (layout_ == MXFP_LAYOUT_2) {
        OP_CHECK_IF(kvCacheRowStride_ < layout2TokenBundleSize_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row stride is " + std::to_string(kvCacheRowStride_) +
                         " and the per-token bundle size is " + std::to_string(layout2TokenBundleSize_))
                            .c_str(),
                        "The row stride (headDim) of input cache must be greater than or equal to the per-token "
                        "bundle size"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kvCacheBlockStride_ < kvCacheBlockSize_ * kvCacheRowStride_,
                    OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache",
                                               ("block_stride is " + std::to_string(kvCacheBlockStride_) +
                                                " with blockSize=" + std::to_string(kvCacheBlockSize_) +
                                                " and headDim=" + std::to_string(kvCacheRowStride_))
                                                   .c_str(),
                                               ("block_stride must be greater than or equal to blockSize * headDim = " +
                                                std::to_string(kvCacheBlockSize_ * kvCacheRowStride_))
                                                   .c_str()),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(kvCacheRowStride_ < kvCacheCol_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row width is " + std::to_string(kvCacheRowStride_) +
                         " and the required per-token length kvCacheCol is " + std::to_string(kvCacheCol_))
                            .c_str(),
                        "The row width (headDim) of input cache must be greater than or equal to kvCacheCol"),
                    return ge::GRAPH_FAILED);
    }

    // 分核沿用 bs 切分公式（与 mxfp/legacy 一致）
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = static_cast<uint64_t>(std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_)));
    rowOfTailBlock_ = bs_ - (static_cast<int64_t>(usedCoreNums_) - 1) * rowOfFormerBlock_;

    // 优先保证整行 group 能参与量化（rowUbCap 为 groupsPerRow 整数倍），再保证 256 对齐后；
    // 同时按 kernel InitBuffer 的精确 UB 记账校验（含 32B 行距 scale 输出槽与非对齐读预留）
    const int64_t groupsPerRow = scaleCol_;
    const int64_t slotElementBytes = slotMappingDtype_ == ge::DT_INT64 ? sizeof(int64_t) : sizeof(int32_t);
    const int64_t ubAvailable = static_cast<int64_t>(ubSize_) - HIF4_RESERVED_UB_SIZE;
    int64_t ubCap = ubAvailable > 0 ? ubAvailable / HIFP4_ONE_GROUP_UB_BYTES : 0;
    int64_t rowUbCap = ubCap / groupsPerRow * groupsPerRow;
    while (rowUbCap > 0 && (RoundUp(rowUbCap, HIF4_GROUP_ALIGN) > ubCap ||
                            Hif4UbBytesOf(rowUbCap, groupsPerRow, slotElementBytes) > ubAvailable)) {
        rowUbCap -= groupsPerRow;
    }
    alignGroupNum_ = RoundUp(rowUbCap, HIF4_GROUP_ALIGN);
    rowFactor_ = rowUbCap / groupsPerRow;
    OP_CHECK_IF(rowFactor_ <= 0,
                OP_LOGE(context_->GetNodeName(), "UB is insufficient for one hif4 row, ubSize=%lu, d=%ld", ubSize_, d_),
                return ge::GRAPH_FAILED);
    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    // 尾批行数：整除记满批 rowFactor，非整除为余数（kernel RowsInLoop 据此取最后一批的实际行数）
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;

    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_kvCacheCol(kvCacheCol_);
    tilingData_.set_kvCacheRowStride(kvCacheRowStride_);
    tilingData_.set_kvCacheBlockSize(kvCacheBlockSize_);
    tilingData_.set_kvCacheBlockStride(kvCacheBlockStride_);
    tilingData_.set_scaleCol(scaleCol_);
    tilingData_.set_concatCol(concatCol);
    tilingData_.set_quantMode(quantMode_);
    tilingData_.set_roundScale(roundScale_);
    tilingData_.set_perGroupSize(quantGroupSize_);
    tilingData_.set_padCol(padCol);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_usedCoreNum(static_cast<int64_t>(usedCoreNums_));
    tilingData_.set_alignGroupNum(alignGroupNum_);
    tilingData_.set_scalesAttr(scalesAttr_);
    tilingData_.set_layout(layout_);
    tilingData_.set_cacheRows(cacheRows_);
    tilingData_.set_dataCol(dataCol_);
    tilingData_.set_scaleBytes(scaleBytes_);
    tilingData_.set_layout2TokenBundleSize(layout2TokenBundleSize_);
    tilingData_.set_layout2CacheCol(layout2CacheCol_);

    return ge::GRAPH_SUCCESS;
}

uint64_t KvCompressEpilogTilingArch35::GetHif4TilingKey() const
{
    // 百位区分布局（30xx=layout1 2D，31xx=layout2 4D）；个位预留。
    // kernel 侧仅在 __NPU_ARCH__ == 9201/9202 时编译 3000/3100 分支。
    return layout_ == MXFP_LAYOUT_2 ? 3100UL : 3000UL;
}

bool KvCompressEpilogTilingArch35::IsHif8Mode() const
{
    return quantMode_ == QUANT_MODE_HIF8;
}

ge::graphStatus KvCompressEpilogTilingArch35::DoHif8Tiling()
{
    // cache 布局推导与 mode3/4 完全同构（2D → layout1 / 4D → layout2），直接复用
    if (GetMxfpCacheLayout() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 行格式参数（全行静态量化，无 rope/nope 拆分、无 per-group scale）：
    //   行布局 [data d 字节]（hif8 一元素一字节），行内紧排，无 pad、无 scale 段
    //   整行共用 x_scale（来自属性 x_scale，经 tilingData.scalesAttr 下发 kernel）
    scaleCol_ = 0;
    dataCol_ = d_;
    scaleBytes_ = 0;
    const int64_t concatCol = dataCol_;
    kvCacheCol_ = concatCol;
    const int64_t padCol = 0;
    layout2TokenBundleSize_ = dataCol_;

    if (layout_ == MXFP_LAYOUT_2) {
        OP_CHECK_IF(kvCacheRowStride_ < layout2TokenBundleSize_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row stride is " + std::to_string(kvCacheRowStride_) +
                         " and the per-token bundle size is " + std::to_string(layout2TokenBundleSize_))
                            .c_str(),
                        "The row stride (headDim) of input cache must be greater than or equal to the per-token "
                        "bundle size"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kvCacheBlockStride_ < kvCacheBlockSize_ * kvCacheRowStride_,
                    OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache",
                                               ("block_stride is " + std::to_string(kvCacheBlockStride_) +
                                                " with blockSize=" + std::to_string(kvCacheBlockSize_) +
                                                " and headDim=" + std::to_string(kvCacheRowStride_))
                                                   .c_str(),
                                               ("block_stride must be greater than or equal to blockSize * headDim = " +
                                                std::to_string(kvCacheBlockSize_ * kvCacheRowStride_))
                                                   .c_str()),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(kvCacheRowStride_ < kvCacheCol_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "cache",
                        ("cache row width is " + std::to_string(kvCacheRowStride_) +
                         " and the required per-token length kvCacheCol is " + std::to_string(kvCacheCol_))
                            .c_str(),
                        "The row width (headDim) of input cache must be greater than or equal to kvCacheCol"),
                    return ge::GRAPH_FAILED);
    }

    // 分核沿用 bs 切分公式（与 mxfp/legacy 一致）
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = static_cast<uint64_t>(std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_)));
    rowOfTailBlock_ = bs_ - (static_cast<int64_t>(usedCoreNums_) - 1) * rowOfFormerBlock_;

    // slot_mapping 支持 int32/int64，按实际 dtype 记账；32B 对齐的尾部余量从保留区扣除
    const int64_t slotElementBytes = slotMappingDtype_ == ge::DT_INT64 ? sizeof(int64_t) : sizeof(int32_t);
    const int64_t singleRowBytes =
        HIFP_QUE_DEPTH * (RoundUp(d_ * static_cast<int64_t>(sizeof(uint16_t)), HIF8_ROW_ALIGN) +
                          RoundUp(d_ * static_cast<int64_t>(sizeof(uint8_t)), HIF8_ROW_ALIGN)) +
        slotElementBytes;

    int64_t rowFactor = 0;
    int64_t low = 1;
    int64_t high = rowOfFormerBlock_;
    int64_t maxBytes = static_cast<int64_t>(ubSize_) - HIF8_RESERVED_UB_SIZE - HIF8_ROW_ALIGN;

    while (low <= high) {
        int64_t mid = low + (high - low) / 2;
        if (mid * singleRowBytes <= maxBytes) {
            rowFactor = mid;
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    OP_CHECK_IF(rowFactor == 0,
                OP_LOGE(context_->GetNodeName(), "UB is insufficient for one hif8 row, ubSize=%lu, d=%ld", ubSize_, d_),
                return ge::GRAPH_FAILED);
    rowFactor_ = rowFactor;
    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;

    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_kvCacheCol(kvCacheCol_);
    tilingData_.set_kvCacheRowStride(kvCacheRowStride_);
    tilingData_.set_kvCacheBlockSize(kvCacheBlockSize_);
    tilingData_.set_kvCacheBlockStride(kvCacheBlockStride_);
    tilingData_.set_scaleCol(scaleCol_);
    tilingData_.set_concatCol(concatCol);
    tilingData_.set_quantMode(quantMode_);
    tilingData_.set_roundScale(roundScale_);
    tilingData_.set_perGroupSize(quantGroupSize_);
    tilingData_.set_padCol(padCol);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_usedCoreNum(static_cast<int64_t>(usedCoreNums_));
    tilingData_.set_scalesAttr(scalesAttr_);
    tilingData_.set_layout(layout_);
    tilingData_.set_cacheRows(cacheRows_);
    tilingData_.set_dataCol(dataCol_);
    tilingData_.set_scaleBytes(scaleBytes_);
    tilingData_.set_layout2TokenBundleSize(layout2TokenBundleSize_);
    tilingData_.set_layout2CacheCol(layout2CacheCol_);

    return ge::GRAPH_SUCCESS;
}

uint64_t KvCompressEpilogTilingArch35::GetHif8TilingKey() const
{
    // 百位区分布局（40xx=layout1 2D，41xx=layout2 4D）；个位预留。
    return layout_ == MXFP_LAYOUT_2 ? 4100UL : 4000UL;
}

bool KvCompressEpilogTilingArch35::IsFullRowFpE8m0() const
{
    return quantMode_ == QUANT_MODE_ROW_FP4_E8M0 || quantMode_ == QUANT_MODE_ROW_FP8_E8M0;
}

static std::string RowFpE8m0StridesToString(const gert::Stride& strides)
{
    std::ostringstream result;
    result << "[";
    const int64_t rank = static_cast<int64_t>(strides.GetDimNum());
    for (int64_t i = 0; i < rank; ++i) {
        result << (i == 0 ? "" : ", ") << strides.GetStride(i);
    }
    result << "]";
    return result.str();
}

ge::graphStatus KvCompressEpilogTilingArch35::ValidateRowFpE8m0Shapes()
{
    const auto& xShape = context_->GetInputShape(X_INPUT_INDEX)->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(xShape.GetDimNum()), "2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        d_ <= 0 || d_ > MXFP_D_LENGTH_MAX || d_ % ROW_FP_E8M0_D_ALIGNMENT != 0 || d_ % quantGroupSize_ != 0,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(xShape),
                                              "Expected [T, D] with 0 < D <= 8192 and D divisible by " +
                                                  std::to_string(std::max(ROW_FP_E8M0_D_ALIGNMENT, quantGroupSize_)) +
                                                  " for quant_group_size " + std::to_string(quantGroupSize_)),
        return ge::GRAPH_FAILED);
    // A dense TensorV2 may carry an empty stride descriptor.
    const auto* xStride = context_->GetInputStride(X_INPUT_INDEX);
    const auto* slotStride = context_->GetInputStride(SLOT_MAPPING_INDEX);
    OP_CHECK_IF(xStride && xStride->GetDimNum() == 2 &&
                    (xStride->GetStride(1) != 1 || (bs_ > 1 && xStride->GetStride(0) != d_)),
                OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "x", RowFpE8m0StridesToString(*xStride),
                                           "[" + std::to_string(d_) + ", 1] (the first stride is ignored for T=1)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(slotStride && slotStride->GetDimNum() == 1 && bs_ > 1 && slotStride->GetStride(0) != 1,
                OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "slot_mapping",
                                           RowFpE8m0StridesToString(*slotStride), "[1]"),
                return ge::GRAPH_FAILED);
    return GetRowFpE8m0CacheLayout();
}

ge::graphStatus KvCompressEpilogTilingArch35::GetRowFpE8m0CacheLayout()
{
    const auto* cache = context_->GetInputShape(KV_COMPRESS_CACHE_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, cache);
    const auto& shape = cache->GetShape();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank != 2 && rank != 4,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "cache", std::to_string(rank), "2 or 4"),
                return ge::GRAPH_FAILED);
    const auto* strides = context_->GetInputStride(KV_COMPRESS_CACHE_INPUT_INDEX);
    const bool hasStrides = strides != nullptr && static_cast<int64_t>(strides->GetDimNum()) == rank;
    dataCol_ = quantMode_ == QUANT_MODE_ROW_FP4_E8M0 ? d_ / 2 : d_;
    scaleCol_ = d_ / quantGroupSize_;
    const int64_t recordBytes = dataCol_ + scaleCol_;
    const int64_t width = rank == 2 ? recordBytes : ROW_FP_E8M0_SLOTS_PER_ROW * recordBytes;
    if (rank == 2) {
        const int64_t rows = shape.GetDim(0);
        OP_CHECK_IF(rows <= 0 || shape.GetDim(1) != width,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "cache", Ops::Base::ToString(shape),
                                                          "Expected [N, " + std::to_string(width) + "] with N > 0"),
                    return ge::GRAPH_FAILED);
        // A single row never uses stride(0).
        kvCacheRowStride_ = hasStrides && rows > 1 ? strides->GetStride(0) : width;
        OP_CHECK_IF(hasStrides && (strides->GetStride(1) != 1 || kvCacheRowStride_ < width),
                    OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache", RowFpE8m0StridesToString(*strides),
                                               "[s, 1] with s >= " + std::to_string(width) + " when N > 1"),
                    return ge::GRAPH_FAILED);
        layout_ = MXFP_LAYOUT_1;
        cacheRows_ = rows;
    } else {
        const int64_t blocks = shape.GetDim(0);
        const int64_t rows = shape.GetDim(1);
        OP_CHECK_IF(blocks <= 0 || rows <= 0 || shape.GetDim(2) != 1 || shape.GetDim(3) != width,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context_->GetNodeName(), "cache", Ops::Base::ToString(shape),
                        "Expected [B, H, 1, " + std::to_string(width) + "] with B > 0 and H > 0"),
                    return ge::GRAPH_FAILED);
        kvCacheRowStride_ = hasStrides ? strides->GetStride(1) : width;
        const int64_t blockStride = hasStrides ? strides->GetStride(0) : 0;
        OP_CHECK_IF(hasStrides && (kvCacheRowStride_ < width || blockStride != rows * kvCacheRowStride_ ||
                                   strides->GetStride(2) != width || strides->GetStride(3) != 1),
                    OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "cache", RowFpE8m0StridesToString(*strides),
                                               "[" + std::to_string(rows) + "*s, s, " + std::to_string(width) +
                                                   ", 1] with s >= " + std::to_string(width)),
                    return ge::GRAPH_FAILED);
        layout_ = MXFP_LAYOUT_2;
        cacheRows_ = blocks * rows * ROW_FP_E8M0_SLOTS_PER_ROW;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::DoFullRowFpE8m0Tiling()
{
    // Both MX formats reserve two complete input/output buffers and a VF guard per input.
    const int64_t xRowBytes = d_ * X_ELEMENT_BYTES;
    const int64_t cacheRowBytes = dataCol_ + RoundUp(scaleCol_, BLOCK_SIZE);
    constexpr int64_t bufferNum = 2;
    int64_t scratchRowBytes = 0;
    int64_t inputGuardBytes = VECTOR_REG_BYTES;
    if (quantGroupSize_ == MXFP_GROUP_SIZE_32) {
        // One FP32 amax and one BF16 inverse per group. Scale VF loads a full FP32 register.
        constexpr int64_t groupsPerReg = VECTOR_REG_BYTES / sizeof(float);
        scratchRowBytes = RoundUp(scaleCol_, groupsPerReg) * (sizeof(float) + sizeof(uint16_t));
        // The last deinterleaved load reads two registers, even for a partial row.
        inputGuardBytes = RoundUp(xRowBytes, 2 * VECTOR_REG_BYTES) - xRowBytes;
    }
    const int64_t singleRowBytes = bufferNum * (xRowBytes + cacheRowBytes) + scratchRowBytes;
    const int64_t guardBytes = bufferNum * inputGuardBytes;

    rowFactor_ = 0;
    int64_t low = 1;
    int64_t high = std::min<int64_t>(bs_, UINT16_MAX);
    while (low <= high) {
        const int64_t mid = low + (high - low) / 2;
        if (static_cast<uint64_t>(guardBytes + mid * singleRowBytes) <= ubSize_) {
            rowFactor_ = mid;
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    OP_CHECK_IF(rowFactor_ == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "x", "[" + std::to_string(bs_) + ", " + std::to_string(d_) + "]",
                    "Reduce D so one row fits in UB. Required " + std::to_string(guardBytes + singleRowBytes) +
                        " bytes including double buffers and scratch, available " + std::to_string(ubSize_) + " bytes"),
                return ge::GRAPH_FAILED);

    // Use the same former/tail block tiling fields as SwigluGroupQuant.
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_));
    rowOfTailBlock_ = bs_ - (usedCoreNums_ - 1) * rowOfFormerBlock_;
    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;

    tilingData_.set_quantMode(quantMode_);
    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_layout(layout_);
    tilingData_.set_perGroupSize(quantGroupSize_);
    tilingData_.set_cacheRows(cacheRows_);
    tilingData_.set_kvCacheRowStride(kvCacheRowStride_);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_scaleCol(scaleCol_);
    tilingData_.set_dataCol(dataCol_);
    tilingData_.set_scaleBytes(scaleCol_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::GetShapeAttrsInfo()
{
    OP_CHECK_IF(context_ == nullptr, OP_LOGE("KvCompressEpilog", "context can not be nullptr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetInputShapes() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetInputShapes failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAttributes() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetAttributes failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetDtypeInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetDtypeInfo failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ValidateShapes() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "ValidateShapes failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ValidateDtypes() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "ValidateDtypes failed"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KvCompressEpilogTilingArch35::RunTiling()
{
    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetShapeAttrsInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetShapeAttrsInfo failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(DoOpTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "CalcOpTiling failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(PostTiling() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "PostTiling failed"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
