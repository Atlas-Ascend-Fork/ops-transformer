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
 * \file rope_quant_kvcache_tiling.cpp
 * \brief
 */
#include <vector>
#include <algorithm>
#include "register/op_def_registry.h"
#include "op_host/tiling_util.h"
#include "rope_quant_kvcache_tiling.h"
using namespace ge;

namespace {
constexpr int64_t TASK_NUM = 2;
constexpr int SIZE_SPLIT_Q = 0;
constexpr int SIZE_SPLIT_K = 1;
constexpr int SIZE_SPLIT_V = 2;
constexpr size_t SIZE_SPLITS_COUNT = 3;
constexpr int KVCACHE_INPUT_INDEX = 5;
constexpr int V_CACHE_INPUT_INDEX = 6;
constexpr int KVCACHE_HEAD_DIM_INDEX = 2;
constexpr int KVCACHE_HIDDEN_DIM_INDEX = 3;
constexpr uint32_t MINIMAL_WORKSPACE = 16 * 1024 * 1024;
} // namespace

namespace optiling {

static bool ValidateInputs(gert::TilingContext* context, const gert::Shape& qkv, const gert::Shape& cache,
                           const int64_t* splits)
{
    constexpr size_t minQkvRank = 3;
    constexpr size_t splitQkvRank = 4;
    constexpr size_t minCacheRank = 4;
    const size_t qkvRank = qkv.GetDimNum();
    const size_t cacheRank = cache.GetDimNum();
    OP_CHECK_IF(
        qkvRank < minQkvRank || cacheRank < minCacheRank,
        OP_LOGE(context, "Expected qkv rank >= 3 and k_cache rank >= 4, got ranks %zu and %zu.", qkvRank, cacheRank),
        return false);
    // Trailing singleton dimensions preserve the strides of the first four cache axes.
    for (size_t axis = minCacheRank; axis < cacheRank; ++axis) {
        OP_CHECK_IF(cache.GetDim(axis) != 1,
                    OP_LOGE(context, "Expected k_cache dimension %zu to be 1, got %ld.", axis, cache.GetDim(axis)),
                    return false);
    }

    // InferShape uses axis 1 for the output sequence length. The kernel writes one token per batch.
    OP_CHECK_IF(qkv.GetDim(1) != 1, OP_LOGE(context, "Expected one token per batch, got %ld.", qkv.GetDim(1)),
                return false);
    const int64_t hiddenSize = cache.GetDim(KVCACHE_HIDDEN_DIM_INDEX);
    const int64_t kvHeads = cache.GetDim(KVCACHE_HEAD_DIM_INDEX);
    OP_CHECK_IF(hiddenSize <= 0, OP_LOGE(context, "k_cache hidden size must be positive, got %ld.", hiddenSize),
                return false);

    // [B,1,H,1] and [B,1,N,D] store one contiguous QKV row per batch.
    int64_t channels = qkv.GetDim(qkvRank - 1);
    if (qkvRank == splitQkvRank && (channels == 1 || channels == hiddenSize)) {
        channels = gert::Shape{qkv.GetDim(qkvRank - 2), channels}.GetShapeSize();
    }
    const int64_t required = gert::Shape{cache.GetDim(0), channels}.GetShapeSize();
    OP_CHECK_IF(channels < 0 || required < 0 || qkv.GetShapeSize() < required,
                OP_LOGE(context, "qkv requires at least %ld rows of width %ld.", cache.GetDim(0), channels),
                return false);

    // Subtract bounded lengths so even malformed attributes cannot overflow the sum.
    const int64_t q = splits[0];
    const int64_t k = splits[1];
    const int64_t v = splits[2];
    OP_CHECK_IF(q < 0 || k < 0 || v < 0 || q > channels || k > channels - q || v != channels - q - k,
                OP_LOGE(context, "Invalid size_splits [%ld, %ld, %ld] for qkv width %ld.", q, k, v, channels),
                return false);
    OP_CHECK_IF(
        q % hiddenSize != 0 || k != v || k % hiddenSize != 0 || k / hiddenSize != kvHeads,
        OP_LOGE(context, "size_splits must match k_cache head count %ld and hidden size %ld.", kvHeads, hiddenSize),
        return false);
    return true;
}

// The kernel consumes contiguous storage, including flattened tables and indices.
// Accept surplus elements as on legacy platforms; reject only undersized buffers.
static bool CheckInputSize(gert::TilingContext* context, size_t index, const char* name, int64_t required)
{
    const auto* shape = context->GetInputShape(index);
    OP_CHECK_IF(shape == nullptr || shape->GetStorageShape().GetShapeSize() < required,
                OP_LOGE(context, "%s requires at least %ld elements.", name, required), return false);
    return true;
}

static bool CheckAuxInputs(gert::TilingContext* context, int64_t batch, int64_t hiddenSize)
{
    constexpr size_t cosIndex = 1;
    constexpr size_t sinIndex = 2;
    constexpr size_t scaleIndex = 3;
    constexpr size_t offsetIndex = 4;
    constexpr size_t indiceIndex = 7;
    // One row per batch, as indexed by cossinBlockOffset in the kernel.
    const int64_t tableSize = gert::Shape{batch, hiddenSize}.GetShapeSize();
    OP_CHECK_IF(batch < 0 || tableSize < 0, OP_LOGE(context, "Invalid RoPE table size."), return false);
    return CheckInputSize(context, cosIndex, "cos", tableSize) && CheckInputSize(context, sinIndex, "sin", tableSize) &&
           CheckInputSize(context, scaleIndex, "quant_scale", hiddenSize) &&
           CheckInputSize(context, offsetIndex, "quant_offset", hiddenSize) &&
           CheckInputSize(context, indiceIndex, "indice", batch);
}

static ge::graphStatus TilingForRopeQuantKvcache(gert::TilingContext* context)
{
    const gert::StorageShape* cacheShape = context->GetInputShape(KVCACHE_INPUT_INDEX);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto attr = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, attr);
    OP_CHECK_IF(attr->GetSize() != SIZE_SPLITS_COUNT, OP_LOGE(context, "size_splits must contain exactly 3 elements."),
                return ge::GRAPH_FAILED);
    const int64_t* attrData = reinterpret_cast<const int64_t*>(attr->GetData());

    const auto* compileInfo = context->GetCompileInfo<RopeQuantKvcacheCompileInfo>();
    const bool isRegbase = context->GetPlatformInfo() != nullptr ?
                               Ops::Transformer::OpTiling::IsRegbaseSocVersion(context) :
                               (compileInfo != nullptr && compileInfo->isRegbase);
    if (isRegbase) {
        const auto* qkv = context->GetInputShape(0);
        const auto* vCacheShape = context->GetInputShape(V_CACHE_INPUT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, qkv);
        OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
        OP_CHECK_NULL_WITH_CONTEXT(context, vCacheShape);
        const auto& cache = cacheShape->GetStorageShape();
        // Both cache writes use the batch stride and token width derived from k_cache.
        OP_CHECK_IF(cache != vCacheShape->GetStorageShape(),
                    OP_LOGE(context, "k_cache and v_cache must have identical storage shapes."),
                    return ge::GRAPH_FAILED);
        if (!ValidateInputs(context, qkv->GetStorageShape(), cache, attrData) ||
            !CheckAuxInputs(context, cache.GetDim(0), cache.GetDim(KVCACHE_HIDDEN_DIM_INDEX))) {
            return ge::GRAPH_FAILED;
        }
    }

    int64_t batch = cacheShape->GetStorageShape().GetDim(0);
    int64_t cacheSeqlen = cacheShape->GetStorageShape().GetDim(1);
    int64_t kvHeadNum = cacheShape->GetStorageShape().GetDim(KVCACHE_HEAD_DIM_INDEX);
    int64_t hiddenSize = cacheShape->GetStorageShape().GetDim(KVCACHE_HIDDEN_DIM_INDEX);
    int64_t qHeadNum = attrData[0] / hiddenSize;

    int64_t coreNumUsed = batch;
    RopeQuantKvcacheTilingData tiling;
    tiling.set_cacheSeqlen(cacheSeqlen);
    tiling.set_qHeadNum(qHeadNum);
    tiling.set_kvHeadNum(kvHeadNum);
    tiling.set_hiddenSize(hiddenSize);
    tiling.set_qHiddenSize(attrData[SIZE_SPLIT_Q]);
    tiling.set_kHiddenSize(attrData[SIZE_SPLIT_K]);
    tiling.set_vHiddenSize(attrData[SIZE_SPLIT_V]);

    context->SetBlockDim(coreNumUsed * TASK_NUM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(
        currentWorkspace == nullptr,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{context->GetNodeName(), "workspace size storage is unavailable during Tiling"})),
        return ge::GRAPH_FAILED);
    currentWorkspace[0] = MINIMAL_WORKSPACE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForRopeQuantKvcache(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<RopeQuantKvcacheCompileInfo>();
    // Cache the architecture when available. Older callers may omit compile info.
    if (compileInfo != nullptr) {
        compileInfo->isRegbase =
            context->GetPlatformInfo() != nullptr && Ops::Transformer::OpTiling::IsRegbaseSocVersion(context);
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RopeQuantKvcache)
    .Tiling(TilingForRopeQuantKvcache)
    .TilingParse<RopeQuantKvcacheCompileInfo>(TilingPrepareForRopeQuantKvcache);
} // namespace optiling
