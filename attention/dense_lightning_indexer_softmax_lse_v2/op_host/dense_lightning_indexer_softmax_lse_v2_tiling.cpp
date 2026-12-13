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
 * \file dense_lightning_indexer_softmax_lse_v2_tiling.cpp
 * \brief
 */

#include "dense_lightning_indexer_softmax_lse_v2_tiling.h"
#include "dense_lightning_indexer_softmax_lse_v2_tiling_check.h"
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/util/op_const_def.h"

using namespace ge;

namespace optiling {

ge::graphStatus DenseLISoftmaxLseV2CompileInfo::ParamCheck(
    gert::TilingContext* context, int64_t layout, int64_t maskMode, int64_t cmpRatio, const std::string& layoutQStr,
    const std::string& layoutKStr, int64_t bSize, int64_t s1Size, int64_t s2Size, int64_t n1Size, int64_t n2Size,
    int64_t dSize, int64_t keyB, int64_t keyD, int64_t weightB, int64_t weightS1, int64_t weightN1, int64_t outDim0,
    int64_t outDim1, int64_t outDim2)
{
    OP_CHECK_IF(layoutQStr != layoutKStr,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "layoutQ, layoutK",
                                                       layoutQStr + ", " + layoutKStr, "Both layouts must match."),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(maskMode != 0 && maskMode != 3,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "maskMode", std::to_string(maskMode), "0 or 3"),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(cmpRatio < 1 || cmpRatio > 128,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "cmpRatio", std::to_string(cmpRatio), "[1, 128]"),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(dSize != 128,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "query_index D", std::to_string(dSize), "128"),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(
        keyD != dSize,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "key_index D", std::to_string(keyD), std::to_string(dSize)),
        return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(n1Size < 1 || n1Size > 128,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "query_index N", std::to_string(n1Size), "[1, 128]"),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(n2Size != 1,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "key_index N", std::to_string(n2Size), "1"),
                return ge::GRAPH_PARAM_INVALID);

    OP_CHECK_IF(bSize <= 0,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "batch_size", std::to_string(bSize), "> 0"),
                return ge::GRAPH_PARAM_INVALID);

    if (layout == 0) {
        OP_CHECK_IF(keyB != bSize,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "key_index B", std::to_string(keyB),
                                              std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(s1Size <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "query_index S1", std::to_string(s1Size), "> 0"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(s2Size < 0,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "key_index S2", std::to_string(s2Size), ">= 0"),
                    return ge::GRAPH_PARAM_INVALID);
    } else {
        OP_CHECK_IF(s1Size <= 0,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "query_index T1", std::to_string(s1Size), "> 0"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(s2Size < 0,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "key_index T2", std::to_string(s2Size), ">= 0"),
                    return ge::GRAPH_PARAM_INVALID);
    }

    if (layout == 1) {
        auto cuSeqLensQShape = context->GetOptionalInputShape(3);
        OP_CHECK_IF(cuSeqLensQShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "cu_seq_lens_q (layoutQ=TND)"),
                    return ge::GRAPH_PARAM_INVALID);
        auto cuSeqLensKShape = context->GetOptionalInputShape(4);
        OP_CHECK_IF(cuSeqLensKShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "cu_seq_lens_k (layoutK=TND)"),
                    return ge::GRAPH_PARAM_INVALID);
    }

    if (maskMode == 3 && cmpRatio > 1) {
        auto cmpResidualKShape = context->GetOptionalInputShape(7);
        OP_CHECK_IF(cmpResidualKShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "cmp_residual_k (maskMode=3 and cmpRatio>1)"),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto cuSeqLensQShape = context->GetOptionalInputShape(3);
    if (cuSeqLensQShape != nullptr) {
        OP_CHECK_IF(cuSeqLensQShape->GetStorageShape().GetDim(0) != bSize + 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "cu_seq_lens_q",
                                                  std::to_string(cuSeqLensQShape->GetStorageShape().GetDim(0)),
                                                  std::to_string(bSize + 1)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto cuSeqLensKShape = context->GetOptionalInputShape(4);
    if (cuSeqLensKShape != nullptr) {
        OP_CHECK_IF(cuSeqLensKShape->GetStorageShape().GetDim(0) != bSize + 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "cu_seq_lens_k",
                                                  std::to_string(cuSeqLensKShape->GetStorageShape().GetDim(0)),
                                                  std::to_string(bSize + 1)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto seqUsedQShape = context->GetOptionalInputShape(5);
    if (seqUsedQShape != nullptr) {
        OP_CHECK_IF(seqUsedQShape->GetStorageShape().GetDim(0) != bSize,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "seq_used_q",
                                                  std::to_string(seqUsedQShape->GetStorageShape().GetDim(0)),
                                                  std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto seqUsedKShape = context->GetOptionalInputShape(6);
    if (seqUsedKShape != nullptr) {
        OP_CHECK_IF(seqUsedKShape->GetStorageShape().GetDim(0) != bSize,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "seq_used_k",
                                                  std::to_string(seqUsedKShape->GetStorageShape().GetDim(0)),
                                                  std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto cmpResidualKShape = context->GetOptionalInputShape(7);
    if (cmpResidualKShape != nullptr) {
        OP_CHECK_IF(cmpResidualKShape->GetStorageShape().GetDim(0) != bSize,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "cmp_residual_k",
                                                  std::to_string(cmpResidualKShape->GetStorageShape().GetDim(0)),
                                                  std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    if (layout == 0) {
        OP_CHECK_IF(weightB != bSize,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "weight B", std::to_string(weightB),
                                              std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
    }
    OP_CHECK_IF(weightS1 != s1Size,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "weight S1", std::to_string(weightS1),
                                          std::to_string(s1Size)),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(weightN1 != n1Size,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "weight N1", std::to_string(weightN1),
                                          std::to_string(n1Size)),
                return ge::GRAPH_PARAM_INVALID);

    if (layout == 0) {
        OP_CHECK_IF(outDim0 != bSize,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "softmax_lse B", std::to_string(outDim0),
                                              std::to_string(bSize)),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(outDim1 != n2Size,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "softmax_lse N2", std::to_string(outDim1),
                                              std::to_string(n2Size)),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(outDim2 != s1Size,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "softmax_lse S1", std::to_string(outDim2),
                                              std::to_string(s1Size)),
                    return ge::GRAPH_PARAM_INVALID);
    } else {
        OP_CHECK_IF(outDim0 != n2Size,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "softmax_lse N2", std::to_string(outDim0),
                                              std::to_string(n2Size)),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(outDim1 != s1Size,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "softmax_lse T1", std::to_string(outDim1),
                                              std::to_string(s1Size)),
                    return ge::GRAPH_PARAM_INVALID);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DenseLISoftmaxLseV2CompileInfo::CheckShapeDims(gert::TilingContext* context, int64_t layout,
                                                               const gert::StorageShape* queryShape,
                                                               const gert::StorageShape* keyShape,
                                                               const gert::StorageShape* weightShape)
{
    if (layout == 1) {
        // TND: query [T1, N1, D], key [T2, N2, D], weight [T1, N1]
        OP_CHECK_IF(queryShape->GetStorageShape().GetDimNum() != 3,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "query_index",
                                                 std::to_string(queryShape->GetStorageShape().GetDimNum()), "3"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(keyShape->GetStorageShape().GetDimNum() != 3,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "key_index",
                                                 std::to_string(keyShape->GetStorageShape().GetDimNum()), "3"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(weightShape->GetStorageShape().GetDimNum() != 2,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "weight",
                                                 std::to_string(weightShape->GetStorageShape().GetDimNum()), "2"),
                    return ge::GRAPH_PARAM_INVALID);
    } else {
        // BSND: query [B, S1, N1, D], key [B, S2, N2, D], weight [B, S1, N1]
        OP_CHECK_IF(queryShape->GetStorageShape().GetDimNum() != 4,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "query_index",
                                                 std::to_string(queryShape->GetStorageShape().GetDimNum()), "4"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(keyShape->GetStorageShape().GetDimNum() != 4,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "key_index",
                                                 std::to_string(keyShape->GetStorageShape().GetDimNum()), "4"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(weightShape->GetStorageShape().GetDimNum() != 3,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "weight",
                                                 std::to_string(weightShape->GetStorageShape().GetDimNum()), "3"),
                    return ge::GRAPH_PARAM_INVALID);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DenseLightningIndexerSoftmaxLseV2TilingFunc(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context->GetNodeName(), "GetPlatformInfo is nullptr."),
                return ge::GRAPH_PARAM_INVALID);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    if (DenseLILseV2::CheckCoreCounts(context->GetNodeName(), aicNum, aivNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_PARAM_INVALID;
    }

    auto socVersion = ascendcPlatform.GetSocVersion();
    if (!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context)) {
        OP_LOGE(context->GetNodeName(), "SOC Version[%d] is not supported.", static_cast<int32_t>(socVersion));
        return ge::GRAPH_PARAM_INVALID;
    }

    OP_CHECK_IF(context->GetWorkspaceSizes(1) == nullptr,
                OP_LOGE(context->GetNodeName(), "workSpaceSize got from ge is nullptr."),
                return ge::GRAPH_PARAM_INVALID);

    uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    context->SetBlockDim(blockDim);

    // Extract layout attr
    auto attrs = context->GetAttrs();
    int64_t maskMode = 0;
    int64_t cmpRatio = 1;
    int64_t layout = 0; // 0=BSND, 1=TND
    std::string layoutQStr = "BSND";
    std::string layoutKStr = "BSND";
    if (attrs != nullptr) {
        auto maskModePtr = attrs->GetAttrPointer<int64_t>(2);
        auto cmpRatioPtr = attrs->GetAttrPointer<int64_t>(3);
        if (maskModePtr != nullptr) {
            maskMode = *maskModePtr;
        }
        if (cmpRatioPtr != nullptr) {
            cmpRatio = *cmpRatioPtr;
        }
        // Attr indices: 0=layoutQ(String), 1=layoutK(String), 2=maskMode(Int), 3=cmpRatio(Int)
        auto layoutQPtr = attrs->GetAttrPointer<char>(0);
        if (layoutQPtr != nullptr) {
            layoutQStr = std::string(layoutQPtr);
            if (layoutQStr == "TND") {
                layout = 1;
            }
        }
        auto layoutKPtr = attrs->GetAttrPointer<char>(1);
        if (layoutKPtr != nullptr) {
            layoutKStr = std::string(layoutKPtr);
        }
    }

    // Extract runtime dimensions from input shapes.
    auto queryShape = context->GetInputShape(0);
    auto keyShape = context->GetInputShape(1);
    auto weightShape = context->GetInputShape(2);
    OP_CHECK_IF(queryShape == nullptr || keyShape == nullptr || weightShape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "query_index/key_index/weight"),
                return ge::GRAPH_PARAM_INVALID);

    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_IF(outputShape == nullptr, OP_LOGE(context->GetNodeName(), "output shape is null."),
                return ge::GRAPH_PARAM_INVALID);
    auto outputDesc = context->GetOutputDesc(0);
    OP_CHECK_IF(outputDesc == nullptr, OP_LOGE(context->GetNodeName(), "output desc is null."),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(outputDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "softmax_lse",
                                          Ops::Base::ToString(outputDesc->GetDataType()), "float32"),
                return ge::GRAPH_PARAM_INVALID);

    // The aclnn adapter of this op is auto-generated and performs no Contiguous/ViewCopy for the
    // output: a strided output view would be written as if contiguous (misaligned data + OOB
    // writes). Reject non-contiguous output here. Size-1 dims do not participate in addressing
    // and are skipped, same as torch contiguity semantics.
    auto* outStrides = context->GetOutputStride(0);
    const gert::Shape& outShape = outputShape->GetStorageShape();
    if (outStrides != nullptr && outStrides->GetDimNum() == outShape.GetDimNum()) {
        int64_t expectedStride = 1;
        for (size_t i = outShape.GetDimNum(); i > 0; --i) {
            const size_t dim = i - 1;
            const int64_t actualStride = outStrides->GetStride(dim);
            if (outShape.GetDim(dim) != 1 && actualStride != expectedStride) {
                OP_LOGE_FOR_INVALID_STRIDE(context->GetNodeName(), "softmax_lse dimension " + std::to_string(dim),
                                           std::to_string(actualStride), std::to_string(expectedStride));
                return ge::GRAPH_PARAM_INVALID;
            }
            expectedStride *= outShape.GetDim(dim);
        }
    }

    auto queryDesc = context->GetInputDesc(0);
    auto keyDesc = context->GetInputDesc(1);
    auto weightDesc = context->GetInputDesc(2);
    OP_CHECK_IF(queryDesc == nullptr || keyDesc == nullptr || weightDesc == nullptr,
                OP_LOGE(context->GetNodeName(), "query_index, key_index or weight desc is null."),
                return ge::GRAPH_PARAM_INVALID);
    auto queryDType = queryDesc->GetDataType();
    auto keyDType = keyDesc->GetDataType();
    OP_CHECK_IF(queryDType != keyDType,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "key_index", Ops::Base::ToString(keyDType),
                                          Ops::Base::ToString(queryDType)),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(queryDType != ge::DT_FLOAT16 && queryDType != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "query_index", Ops::Base::ToString(queryDType),
                                          "float16 or bfloat16"),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(weightDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "weight",
                                          Ops::Base::ToString(weightDesc->GetDataType()), "float32"),
                return ge::GRAPH_PARAM_INVALID);

    // metadata (optional input index 8) is a mandatory input, must be provided
    OP_CHECK_IF(context->GetOptionalInputShape(8) == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "metadata"), return ge::GRAPH_PARAM_INVALID);

    const char* optInputNames[] = {"cu_seq_lens_q", "cu_seq_lens_k",  "seq_used_q",
                                   "seq_used_k",    "cmp_residual_k", "metadata"};
    for (int32_t i = 3; i <= 8; i++) {
        auto optShape = context->GetOptionalInputShape(i);
        if (optShape == nullptr) {
            continue;
        }
        auto optDesc = context->GetOptionalInputDesc(i);
        if (DenseLILseV2::CheckOptionalInputDesc(context->GetNodeName(), optInputNames[i - 3], *optShape, optDesc) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_PARAM_INVALID;
        }
        OP_CHECK_IF(optDesc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), optInputNames[i - 3],
                                              Ops::Base::ToString(optDesc->GetDataType()), "int32"),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(optShape->GetStorageShape().GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), optInputNames[i - 3],
                                                 std::to_string(optShape->GetStorageShape().GetDimNum()), "1"),
                    return ge::GRAPH_PARAM_INVALID);
    }

    auto dimRet = DenseLISoftmaxLseV2CompileInfo::CheckShapeDims(context, layout, queryShape, keyShape, weightShape);
    OP_CHECK_IF(
        dimRet != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "DenseLISoftmaxLseV2CompileInfo::CheckShapeDims failed."),
        return ge::GRAPH_PARAM_INVALID);

    int64_t bSize;
    int64_t s1Size;
    int64_t n1Size;
    int64_t n2Size;
    int64_t dSize;
    int64_t s2Size;
    int64_t keyB;
    int64_t keyD;
    int64_t weightB;
    int64_t weightS1;
    int64_t weightN1;
    int64_t outDim0 = 0;
    int64_t outDim1 = 0;
    int64_t outDim2 = 0;

    if (layout == 1) {
        // TND: query [T1, N1, D], key [T2, N2, D], weight [T1, N1]
        s1Size = queryShape->GetStorageShape().GetDim(0);
        n1Size = queryShape->GetStorageShape().GetDim(1);
        dSize = queryShape->GetStorageShape().GetDim(2);
        s2Size = keyShape->GetStorageShape().GetDim(0);
        n2Size = keyShape->GetStorageShape().GetDim(1);
        keyD = keyShape->GetStorageShape().GetDim(2);
        keyB = 1;
        weightS1 = weightShape->GetStorageShape().GetDim(0);
        weightN1 = weightShape->GetStorageShape().GetDim(1);
        weightB = 1;
        outDim0 = outputShape->GetStorageShape().GetDim(0);
        outDim1 = outputShape->GetStorageShape().GetDim(1);
        // B from cu_seq_lens_q input (index 3, shape [B+1])
        auto cuSeqLensQShape = context->GetOptionalInputShape(3);
        if (cuSeqLensQShape != nullptr) {
            bSize = cuSeqLensQShape->GetStorageShape().GetDim(0) - 1;
        } else {
            bSize = 1;
        }
    } else {
        // BSND: query [B, S1, N1, D], key [B, S2, N2, D], weight [B, S1, N1]
        bSize = queryShape->GetStorageShape().GetDim(0);
        s1Size = queryShape->GetStorageShape().GetDim(1);
        n1Size = queryShape->GetStorageShape().GetDim(2);
        dSize = queryShape->GetStorageShape().GetDim(3);
        s2Size = keyShape->GetStorageShape().GetDim(1);
        n2Size = keyShape->GetStorageShape().GetDim(2);
        keyB = keyShape->GetStorageShape().GetDim(0);
        keyD = keyShape->GetStorageShape().GetDim(3);
        weightB = weightShape->GetStorageShape().GetDim(0);
        weightS1 = weightShape->GetStorageShape().GetDim(1);
        weightN1 = weightShape->GetStorageShape().GetDim(2);
        outDim0 = outputShape->GetStorageShape().GetDim(0);
        outDim1 = outputShape->GetStorageShape().GetDim(1);
        outDim2 = outputShape->GetStorageShape().GetDim(2);
    }

    // Unified parameter validation
    auto ret = DenseLISoftmaxLseV2CompileInfo::ParamCheck(context, layout, maskMode, cmpRatio, layoutQStr, layoutKStr,
                                                          bSize, s1Size, s2Size, n1Size, n2Size, dSize, keyB, keyD,
                                                          weightB, weightS1, weightN1, outDim0, outDim1, outDim2);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "DenseLISoftmaxLseV2CompileInfo::ParamCheck failed."),
                return ge::GRAPH_PARAM_INVALID);

    // DenseLILseV2Tiling comes from the pypto kernel (.py dataclass) via force-include.
    DenseLILseV2Tiling* tilingData = context->GetTilingData<DenseLILseV2Tiling>();
    tilingData->b = bSize;
    tilingData->s1 = s1Size;
    tilingData->s2 = s2Size;
    tilingData->n1 = n1Size;
    tilingData->d = dSize;

    // Determine if S2 exceeds reduce_sum_vec UB capacity.
    constexpr int64_t TKV = 128;
    constexpr int64_t TKV_HALF = TKV / 2;
    constexpr int64_t KV_CACHE_NUM_ARCH35 = 46832;
    constexpr int64_t KV_CACHE_NUM_ARCH92 = 30448;
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    bool isArch35 = (npuArch == Ops::Base::DAV_3510);
    int64_t kvCacheNum = isArch35 ? KV_CACHE_NUM_ARCH35 : KV_CACHE_NUM_ARCH92;
    int64_t kvTileElems = isArch35 ? TKV_HALF : TKV;
    int64_t s2Tiles = (s2Size + TKV - 1) / TKV;
    int64_t maxUbS2Tiles = kvCacheNum / kvTileElems;
    int64_t isLongS2 = (s2Tiles > maxUbS2Tiles) ? 1 : 0;

    tilingData->cmp_ratio = cmpRatio;
    tilingData->block_num = static_cast<int64_t>(blockDim);

    // Check if optional inputs seq_used_q (index 5) and seq_used_k (index 6) are provided
    int64_t hasSeqUsedQ = (context->GetOptionalInputShape(5) != nullptr) ? 1 : 0;
    int64_t hasSeqUsedK = (context->GetOptionalInputShape(6) != nullptr) ? 1 : 0;

    // TilingKey: bit0=is_long_s2, bit1=has_seq_used_q, bit2=has_seq_used_k,
    //            bits3-4=mask_mode, bit5=layout
    uint64_t tilingKey = static_cast<uint64_t>(isLongS2) | (static_cast<uint64_t>(hasSeqUsedQ) << 1) |
                         (static_cast<uint64_t>(hasSeqUsedK) << 2) | (static_cast<uint64_t>(maskMode) << 3) |
                         (static_cast<uint64_t>(layout) << 5);
    context->SetTilingKey(tilingKey);

    // Workspace: system reserve + workspace_max [1,72] FP32 (288 bytes) + workspace_sum [1,72] FP32 (288 bytes)
    //            + workspace [36, S2] FP32 (for long S2 reduce_sum spill).
    constexpr size_t WS_MAX_BYTES = 288;
    size_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    workspaceSize += WS_MAX_BYTES * 2;
    if (isLongS2) {
        // Align per-core S2 extent up to TKV(128) elements: kernel's long-S2 load
        // (process_long_s2_reduce_sum) reads TKV_HALF(64) elements per half-tile with
        // validshape=[1,64] unconditionally, reaching ceil(s2Size/TKV)*TKV elements per core.
        // Without alignment, tail load reads beyond the per-core workspace allocation when
        // s2Size % TKV != 0.
        int64_t s2SizeAligned = (s2Size + TKV - 1) / TKV * TKV;
        workspaceSize += static_cast<size_t>(blockDim) * static_cast<size_t>(s2SizeAligned) * sizeof(float);
    }
    size_t* workSpaces = context->GetWorkspaceSizes(1);
    workSpaces[0] = workspaceSize;

    OP_LOGI(context->GetNodeName(),
            "DenseLightningIndexerSoftmaxLseV2 tiling completed: blockDim=%u, aivNum=%u, aicNum=%u, "
            "layout=%ld, B=%ld, S1=%ld, S2=%ld, N1=%ld, N2=%ld, D=%ld, isLongS2=%ld, "
            "maskMode=%ld, cmpRatio=%ld, hasSeqUsedQ=%ld, hasSeqUsedK=%ld, workspaceSize=%zu.",
            blockDim, aivNum, aicNum, layout, bSize, s1Size, s2Size, n1Size, n2Size, dSize, isLongS2, maskMode,
            cmpRatio, hasSeqUsedQ, hasSeqUsedK, workspaceSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDenseLightningIndexerSoftmaxLseV2(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DenseLightningIndexerSoftmaxLseV2)
    .Tiling(DenseLightningIndexerSoftmaxLseV2TilingFunc)
    .TilingParse<DenseLISoftmaxLseV2CompileInfo>(TilingParseForDenseLightningIndexerSoftmaxLseV2);

} // namespace optiling
