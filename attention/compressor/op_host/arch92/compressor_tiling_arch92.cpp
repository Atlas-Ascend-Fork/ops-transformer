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
 * \file compressor_tiling_arch92.cpp
 * \brief
 */

#include <functional>
#include <limits>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "compressor_tiling_arch92.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace {

constexpr uint32_t COMPRESSOR_K_SPLIT_ALIGNMENT = 128; // 256 bytes in FP16/BF16 elements
constexpr uint32_t MIN_SPLIT_K_SLICES = 2;
constexpr uint32_t TARGET_BATCH_SPLIT_ROUNDS = 2;

uint32_t GetBatchSplitMGroupNum(uint32_t mBaseNum, uint32_t coreGroups)
{
    uint32_t mGroupNum = (mBaseNum + TARGET_BATCH_SPLIT_ROUNDS - 1U) / TARGET_BATCH_SPLIT_ROUNDS;
    while (mGroupNum > 1U && coreGroups % mGroupNum != 0U) {
        --mGroupNum;
    }
    return mGroupNum;
}

const std::map<std::string, std::vector<ge::DataType>> DTYPE_SUPPORT_MAP = {
    {X_NAME, {ge::DT_BF16, ge::DT_FLOAT16}},
    {WKV_NAME, {ge::DT_BF16, ge::DT_FLOAT16}},
    {WGATE_NAME, {ge::DT_BF16, ge::DT_FLOAT16}},
    {STATE_CACHE_NAME, {ge::DT_FLOAT}},
    {APE_NAME, {ge::DT_FLOAT}},
    {STATE_BLOCK_TABLE_NAME, {ge::DT_INT32}},
    {CU_SEQLENS_NAME, {ge::DT_INT32}},
    {SEQUSED_NAME, {ge::DT_INT32}},
    {START_POS_NAME, {ge::DT_INT32}},
    {CMP_KV_NAME, {ge::DT_BF16, ge::DT_FLOAT16}},
    {SOFTMAX_SCORE_NAME, {ge::DT_FLOAT}},
    {KV_NAME, {ge::DT_FLOAT}}};

const std::map<std::string, std::vector<uint32_t>> DIM_NUM_MAP = {
    {X_NAME, {COMPRESSOR_DIM_NUM_2, COMPRESSOR_DIM_NUM_3}},
    {WKV_NAME, {COMPRESSOR_DIM_NUM_2}},
    {WGATE_NAME, {COMPRESSOR_DIM_NUM_2}},
    {STATE_CACHE_NAME, {COMPRESSOR_DIM_NUM_3}},
    {APE_NAME, {COMPRESSOR_DIM_NUM_2}},
    {STATE_BLOCK_TABLE_NAME, {COMPRESSOR_DIM_NUM_2, COMPRESSOR_DIM_NUM_1}},
    {CU_SEQLENS_NAME, {COMPRESSOR_DIM_NUM_1}},
    {SEQUSED_NAME, {COMPRESSOR_DIM_NUM_1}},
    {START_POS_NAME, {COMPRESSOR_DIM_NUM_1}},
    {CMP_KV_NAME, {COMPRESSOR_DIM_NUM_2, COMPRESSOR_DIM_NUM_3}},
    {SOFTMAX_SCORE_NAME, {COMPRESSOR_DIM_NUM_3, COMPRESSOR_DIM_NUM_4}},
    {KV_NAME, {COMPRESSOR_DIM_NUM_3, COMPRESSOR_DIM_NUM_4}}};

const std::map<std::string, uint32_t> LAYOUT_DIM_MAP = {
    {"BSH", COMPRESSOR_DIM_NUM_3},
    {"TH", COMPRESSOR_DIM_NUM_2},
};

const std::vector<int64_t> COFF{1, 2};
const std::vector<uint32_t> HEAD_DIM{128, 512};
const std::vector<int64_t> CACHE_MODE{1, 2};

// cu_seqlens 首维恒等于 batchSize + 1，因此至少为 1（为 0 时 batchSize 会下溢）
constexpr uint32_t CU_SEQLENS_MIN_DIM0 = 1;

template <typename T>
ge::graphStatus GetAttr(const gert::RuntimeAttrs* attrs, size_t index, const std::string& name, const char* opName,
                        T& out)
{
    const T* ptr = attrs->GetAttrPointer<T>(index);
    OP_CHECK_IF(ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, name), return ge::GRAPH_FAILED);
    out = *ptr;
    return ge::GRAPH_SUCCESS;
}

std::string LayoutTypeToStr(LayoutType layout)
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

ge::graphStatus CompressorTiling::ConvertRequiredParams(gert::TilingContext& context,
                                                        CompressorContext& compressorContext)
{
    compressorContext.x.desc = context.GetRequiredInputDesc(TOKEN_X_INPUT_INDEX);
    compressorContext.x.shape = context.GetRequiredInputShape(TOKEN_X_INPUT_INDEX);
    OP_CHECK_IF(compressorContext.x.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), X_NAME, "x shape is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(compressorContext.x.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), X_NAME, "x desc is nullptr"),
                return ge::GRAPH_FAILED);
    compressorContext.wkv.desc = context.GetRequiredInputDesc(WEIGHT_KV_INPUT_INDEX);
    compressorContext.wkv.shape = context.GetRequiredInputShape(WEIGHT_KV_INPUT_INDEX);
    compressorContext.wgate.desc = context.GetRequiredInputDesc(WEIGHT_WGATE_INPUT_INDEX);
    compressorContext.wgate.shape = context.GetRequiredInputShape(WEIGHT_WGATE_INPUT_INDEX);
    compressorContext.stateCache.desc = context.GetRequiredInputDesc(STATE_CACHE_INPUT_INDEX);
    compressorContext.stateCache.shape = context.GetRequiredInputShape(STATE_CACHE_INPUT_INDEX);
    compressorContext.ape.desc = context.GetOptionalInputDesc(APE_INPUT_INDEX);
    compressorContext.ape.shape = context.GetOptionalInputShape(APE_INPUT_INDEX);
    compressorContext.hasApe = (compressorContext.ape.shape != nullptr);

    compressorContext.cmpKv.desc = context.GetOutputDesc(CMP_KV_OUTPUT_INDEX);
    compressorContext.cmpKv.shape = context.GetOutputShape(CMP_KV_OUTPUT_INDEX);

    compressorContext.softmaxScore.desc = context.GetOutputDesc(SOFTMAX_SCORE_OUTPUT_INDEX);
    compressorContext.softmaxScore.shape = context.GetOutputShape(SOFTMAX_SCORE_OUTPUT_INDEX);
    compressorContext.kv.desc = context.GetOutputDesc(KV_OUTPUT_INDEX);
    compressorContext.kv.shape = context.GetOutputShape(KV_OUTPUT_INDEX);

    compressorContext.dtype = compressorContext.x.desc->GetDataType();
    auto xDimNum = compressorContext.x.shape->GetStorageShape().GetDimNum();
    if (xDimNum == COMPRESSOR_DIM_NUM_3) {
        compressorContext.layout = LayoutType::LAYOUT_BSH;
    } else if (xDimNum == COMPRESSOR_DIM_NUM_2) {
        compressorContext.layout = LayoutType::LAYOUT_TH;
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_.c_str(), X_NAME, std::to_string(xDimNum),
                                                 "x dimension should be 2 or 3");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void CompressorTiling::ConvertOptionalParams(gert::TilingContext& context, CompressorContext& compressorContext)
{
    compressorContext.stateBlockTable.desc = context.GetOptionalInputDesc(STATE_BLOCK_TABLE_INPUT_INDEX);
    compressorContext.stateBlockTable.shape = context.GetOptionalInputShape(STATE_BLOCK_TABLE_INPUT_INDEX);
    compressorContext.cuSeqlens.desc = context.GetOptionalInputDesc(CU_SEQ_LEN_INPUT_INDEX);
    compressorContext.cuSeqlens.shape = context.GetOptionalInputShape(CU_SEQ_LEN_INPUT_INDEX);
    compressorContext.seqUsed.desc = context.GetOptionalInputDesc(SEQ_USED_INPUT_INDEX);
    compressorContext.seqUsed.shape = context.GetOptionalInputShape(SEQ_USED_INPUT_INDEX);
    compressorContext.startPos.desc = context.GetOptionalInputDesc(START_POS_INPUT_INDEX);
    compressorContext.startPos.shape = context.GetOptionalInputShape(START_POS_INPUT_INDEX);
}

ge::graphStatus CompressorTiling::ConvertContext(gert::TilingContext& context, CompressorContext& compressorContext)
{
    OP_LOGI(opName_.c_str(), "getting context");

    compressorContext.opType = context.GetNodeType();
    compressorContext.platformInfo = context.GetPlatformInfo();
    OP_CHECK_IF(ConvertRequiredParams(context, compressorContext) != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    ConvertOptionalParams(context, compressorContext);

    auto attrs = context.GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "attrs", "attrs got from TilingContext is nullptr"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetAttr(attrs, COFF_ATTR_INDEX, COFF_NAME, opName_.c_str(), compressorContext.coff) != ge::GRAPH_SUCCESS, ,
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAttr(attrs, CMP_RATIO_ATTR_INDEX, CMP_RATIO_NAME, opName_.c_str(), compressorContext.cmpRatio) !=
                    ge::GRAPH_SUCCESS,
                , return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAttr(attrs, CACHE_MODE_ATTR_INDEX, CACHE_MODE_NAME, opName_.c_str(), compressorContext.cacheMode) !=
                    ge::GRAPH_SUCCESS,
                , return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAttr(attrs, STATE_CACHE_STRIDE_DIM0_ATTR_INDEX, STATE_CACHE_STRIDE_DIM0_NAME, opName_.c_str(),
                        compressorContext.stateCacheStrideDim0) != ge::GRAPH_SUCCESS,
                , return ge::GRAPH_FAILED);
    // grad_enabled 为 OPTIONAL（def 默认 false）：不能用"必选属性判空即失败"的统一读取，
    // 未传时按 false 处理
    const bool* gradEnabledPtr = attrs->GetAttrPointer<bool>(GRAD_ENABLED_ATTR_INDEX);
    compressorContext.gradEnabled = (gradEnabledPtr != nullptr) && *gradEnabledPtr;
    compressorContext.batchConsistency = context.GetDeterministicLevel();
    OP_LOGD(opName_.c_str(), "deterministic_level=%d", context.GetDeterministicLevel());
    OP_CHECK_IF(context.GetWorkspaceSizes(1) == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "workSpaceSize",
                                                         "workSpaceSize got from TilingContext is nullptr"),
                return ge::GRAPH_FAILED);
    compressorContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::GetNpuInfo()
{
    OP_CHECK_IF(context_->platformInfo == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "platformInfo", "platformInfo is nullptr"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum_ == 0 || aivNum_ == 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "aicNum/aivNum", "num of core obtained is 0"),
                return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetBaseInfo()
{
    if (context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_DIM_NUM_3) {
        baseParams_->batchSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0);
        baseParams_->seqSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1);
        baseParams_->hiddenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_2);
        const uint64_t tokenSize = static_cast<uint64_t>(baseParams_->batchSize) * baseParams_->seqSize;
        OP_CHECK_IF(tokenSize > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), "tokenSize", std::to_string(tokenSize),
                                                          "B*S must be within the uint32 range"),
                    return ge::GRAPH_FAILED);
        baseParams_->tokenSize = static_cast<uint32_t>(tokenSize);
    } else {
        baseParams_->batchSize = context_->cuSeqlens.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) - 1;
        baseParams_->tokenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0);
        baseParams_->hiddenSize = context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1);
    }

    baseParams_->headDim = context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) / coff_;
    baseParams_->cmpRatio = static_cast<uint32_t>(cmpRatio_);
    baseParams_->csSize = baseParams_->seqSize - (baseParams_->seqSize % baseParams_->cmpRatio);
    baseParams_->stateCacheStrideDim0 = stateCacheStrideDim0_;
    baseParams_->nSize = 2; // 2:每个核处理两个基本块后做全核同步
    // splitCoreParam 数组容量为 CMP_MAX_AIC_CORE_NUM，核数超过该上界会写越界，这里显式拦截
    OP_CHECK_IF(
        aicNum_ > CMP_MAX_AIC_CORE_NUM,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), "aicNum", std::to_string(aicNum_),
                                              "AI Core num should not exceed " + std::to_string(CMP_MAX_AIC_CORE_NUM)),
        return ge::GRAPH_FAILED);
    baseParams_->usedCoreNum = aicNum_;
    baseParams_->batchConsistency = static_cast<uint32_t>(context_->batchConsistency);
    OP_LOGI(opName_.c_str(), "[TILING] bSize:%u  tSize:%u cmpRatio:%u coff:%u, stateCacheStrideDim0:%llu",
            baseParams_->batchSize, baseParams_->tokenSize, baseParams_->cmpRatio, coff_,
            baseParams_->stateCacheStrideDim0);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetPageAttentionInfo() const
{
    const int64_t blockNum = context_->stateCache.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0);
    OP_CHECK_IF(
        blockNum < 0 || blockNum > std::numeric_limits<uint32_t>::max(),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), STATE_CACHE_NAME, "dim 0=" + std::to_string(blockNum),
                                              "blockNum must be within the uint32 range"),
        return ge::GRAPH_FAILED);
    pageAttentionParams_->blockNum = static_cast<uint32_t>(blockNum);
    pageAttentionParams_->blockSize =
        static_cast<uint32_t>(context_->stateCache.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1));
    if (static_cast<uint8_t>(cacheMode_) == static_cast<uint8_t>(CACHE_MODE::LINEAR_BUFFER)) {
        const int64_t maxBlockNumPerBatch =
            context_->stateBlockTable.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1);
        OP_CHECK_IF(maxBlockNumPerBatch < 0 || maxBlockNumPerBatch > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), STATE_BLOCK_TABLE_NAME,
                                                          "dim 1=" + std::to_string(maxBlockNumPerBatch),
                                                          "maxBlockNumPerBatch must be within the uint32 range"),
                    return ge::GRAPH_FAILED);
        pageAttentionParams_->maxBlockNumPerBatch = static_cast<uint32_t>(maxBlockNumPerBatch);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetWorkSpaceInfo() const
{
    workspaceParams_->dbWorkspaceRatio = DB_WORKSPACE_RATIO;
    workspaceParams_->mm1KvResSize = innerSplitParams_->mBaseSize * baseParams_->headDim * coff_;
    workspaceParams_->mm1ScoreResSize = innerSplitParams_->mBaseSize * baseParams_->headDim * coff_;
    if (coff_ == COFF_VALUE_2) {
        workspaceParams_->vec1TailCacheSize = baseParams_->cmpRatio * baseParams_->headDim;
    }
    workspaceParams_->tempStateCacheSize = innerSplitParams_->mBaseSize * baseParams_->headDim * baseParams_->nSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetTemplateId() const
{
    if (context_->templateId == TemplateId::EMPTY_X) {
        return ge::GRAPH_SUCCESS;
    }
    // ring 下若 block_size 覆盖不了"整段 chunk + 读窗口"，FULL_LOAD 的
    // "先整段写 state、再读 state"可能与本次读同槽；此时回退 NORMAL 模板，
    // 由 NORMAL 按 batch 判定读写顺序（见 compressor_block_vec_normal_arch92.h）。
    // 只有不传 ape（V2 接口）才走"末尾 min(seqUsed, bs)"的新窗口；传入 ape 保持原压缩尾部窗口。
    bool fullLoadConflictFallback = false;
    if (!context_->hasApe && static_cast<uint8_t>(cacheMode_) == static_cast<uint8_t>(CACHE_MODE::RING_BUFFER)) {
        uint64_t requiredBlockSize = static_cast<uint64_t>(baseParams_->seqSize) +
                                     static_cast<uint64_t>(coff_) * static_cast<uint64_t>(cmpRatio_) - 1U;
        fullLoadConflictFallback = static_cast<uint64_t>(pageAttentionParams_->blockSize) < requiredBlockSize;
    }
    // 设置高性能模板（arch92 准入阈值；本实现只被 DAV_9201/DAV_9202 分发到，不再做运行时架构判定）
    if (!fullLoadConflictFallback && context_->layout == LayoutType::LAYOUT_BSH &&
        baseParams_->seqSize <= FULL_LOAD_MAX_SEQ_SIZE && baseParams_->tokenSize <= FULL_LOAD_MAX_TOKEN_SIZE) {
        context_->templateId = TemplateId::FULL_LOAD;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetFullLoadSplitInfo() const
{
    constexpr uint32_t M_BASE_TARGET = 256; // 256: 核间切分 M 轴基本块目标值
    uint32_t seqSize = baseParams_->seqSize != 0 ? baseParams_->seqSize : 1U;
    innerSplitParams_->mBaseSize = M_BASE_TARGET - (M_BASE_TARGET % seqSize);
    innerSplitParams_->dBaseSize = 256 / (coff_ * 2); // nBase = dBase * coff * 2
    uint32_t dBaseNum = baseParams_->headDim / innerSplitParams_->dBaseSize;
    uint32_t mBaseNum = Ops::Base::CeilDiv<uint64_t>(baseParams_->tokenSize, innerSplitParams_->mBaseSize);
    baseParams_->mGroupNum = mBaseNum;
    baseParams_->coreGroupNum = baseParams_->usedCoreNum / dBaseNum;
    const uint32_t coreGroups = baseParams_->coreGroupNum;
    const bool canSplitK = coreGroups >= MIN_SPLIT_K_SLICES && baseParams_->batchConsistency != BATCH_CONSISTENCY;
    if (coreGroups < mBaseNum || (canSplitK && mBaseNum > coreGroups / MIN_SPLIT_K_SLICES)) {
        // FULL_LOAD executes one M round. NORMAL can schedule the remaining M tiles.
        context_->templateId = TemplateId::NORMAL;
        return SetNormalSplitInfo();
    }
    baseParams_->kBaseNum = 1;
    baseParams_->kBaseSize = baseParams_->hiddenSize;
    const uint32_t maxKSlices = baseParams_->hiddenSize / COMPRESSOR_K_SPLIT_ALIGNMENT;
    const uint32_t kBaseNum = mBaseNum == 0U ? 1U : std::min(coreGroups / mBaseNum, maxKSlices);
    if (canSplitK && kBaseNum >= MIN_SPLIT_K_SLICES) {
        baseParams_->kBaseNum = kBaseNum;
        baseParams_->kBaseSize = maxKSlices / kBaseNum * COMPRESSOR_K_SPLIT_ALIGNMENT;
        baseParams_->mLoopNum = 1;
        // Give one extra aligned block to each of the first remainder slices.
        const uint32_t largerSlices =
            (baseParams_->hiddenSize - kBaseNum * baseParams_->kBaseSize) / COMPRESSOR_K_SPLIT_ALIGNMENT;
        uint32_t usedGroupNum = mBaseNum * kBaseNum; // 每个D组实际使用的核数
        for (uint32_t i = 0; i < baseParams_->usedCoreNum; i++) {
            baseParams_->splitCoreParam[i].nStart = (i % dBaseNum) * innerSplitParams_->dBaseSize;
            baseParams_->splitCoreParam[i].nEnd = baseParams_->splitCoreParam[i].nStart + innerSplitParams_->dBaseSize;
            uint32_t groupIdx = i / dBaseNum;
            if (groupIdx >= usedGroupNum) {
                // 空闲核，不分配M/K任务
                baseParams_->splitCoreParam[i].mStart = 0;
                baseParams_->splitCoreParam[i].mEnd = 0;
                baseParams_->splitCoreParam[i].kStart = 0;
                baseParams_->splitCoreParam[i].kEnd = 0;
                continue;
            }
            uint32_t mIdx = groupIdx / kBaseNum; // M外层
            uint32_t kIdx = groupIdx % kBaseNum; // K内层
            uint32_t mStart = mIdx * innerSplitParams_->mBaseSize;
            baseParams_->splitCoreParam[i].mStart = mStart;
            baseParams_->splitCoreParam[i].mEnd =
                std::min(mStart + innerSplitParams_->mBaseSize, baseParams_->tokenSize);
            const uint32_t kStart =
                kIdx * baseParams_->kBaseSize + std::min(kIdx, largerSlices) * COMPRESSOR_K_SPLIT_ALIGNMENT;
            const uint32_t kSize = baseParams_->kBaseSize + (kIdx < largerSlices ? COMPRESSOR_K_SPLIT_ALIGNMENT : 0U);
            baseParams_->splitCoreParam[i].kStart = kStart;
            baseParams_->splitCoreParam[i].kEnd = kStart + kSize;
        }
    } else {
        baseParams_->mLoopNum = 1;
        for (uint32_t i = 0; i < baseParams_->usedCoreNum; i++) {
            auto& split = baseParams_->splitCoreParam[i];
            split.nStart = (i % dBaseNum) * innerSplitParams_->dBaseSize;
            split.nEnd = split.nStart + innerSplitParams_->dBaseSize;
            split.kStart = 0;
            split.kEnd = baseParams_->hiddenSize;
            split.mStart = std::min((i / dBaseNum) * innerSplitParams_->mBaseSize, baseParams_->tokenSize);
            split.mEnd = std::min(split.mStart + innerSplitParams_->mBaseSize, baseParams_->tokenSize);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetNormalSplitInfo() const
{
    innerSplitParams_->mBaseSize = 256;         // 256:核间切分，M轴基本块大小
    innerSplitParams_->dBaseSize = 128 / coff_; // 128：核间切分，D轴基本块大小
    uint32_t dBaseNum = baseParams_->headDim / innerSplitParams_->dBaseSize;
    baseParams_->coreGroupNum = std::max(1U, baseParams_->usedCoreNum / dBaseNum);
    uint32_t mBaseNum = Ops::Base::CeilDiv<uint64_t>(baseParams_->tokenSize, innerSplitParams_->mBaseSize);
    const uint32_t coreGroups = baseParams_->coreGroupNum;
    baseParams_->mGroupNum = coreGroups;
    baseParams_->kBaseNum = 1;
    baseParams_->kBaseSize = baseParams_->hiddenSize;
    const uint32_t maxKSlices = baseParams_->hiddenSize / COMPRESSOR_K_SPLIT_ALIGNMENT;
    if (mBaseNum != 0U && coreGroups >= MIN_SPLIT_K_SLICES && maxKSlices >= MIN_SPLIT_K_SLICES &&
        baseParams_->batchConsistency != BATCH_CONSISTENCY) {
        // If two K slices do not fit for all M tiles, schedule fewer M tiles per round.
        const bool splitVecByBatch = context_->layout == LayoutType::LAYOUT_BSH && baseParams_->seqSize > 0U &&
                                     baseParams_->seqSize <= VEC_BATCH_SPLIT_MAX_SEQ_SIZE;
        const bool preferTwoRounds = splitVecByBatch && mBaseNum < coreGroups;
        const uint32_t targetMGroups = preferTwoRounds ? GetBatchSplitMGroupNum(mBaseNum, coreGroups) : mBaseNum;
        const uint32_t kBaseNum = std::min(std::max(coreGroups / targetMGroups, MIN_SPLIT_K_SLICES), maxKSlices);
        baseParams_->kBaseNum = kBaseNum;
        baseParams_->mGroupNum = std::min(targetMGroups, coreGroups / kBaseNum);
        baseParams_->kBaseSize = maxKSlices / kBaseNum * COMPRESSOR_K_SPLIT_ALIGNMENT;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetInnerSplitInfo() const
{
    if (context_->templateId == TemplateId::FULL_LOAD) {
        return SetFullLoadSplitInfo();
    }
    return SetNormalSplitInfo();
}

ge::graphStatus CompressorTiling::CalcWorkSpace()
{
    constexpr uint32_t MM1_RES_ELEM_SIZE = 4;          // 4: fp32
    constexpr uint32_t TEMP_STATE_CACHE_ELEM_SIZE = 4; // 4: fp32
    uint32_t maxGroupNum = std::max(1U, aicNum_ / (baseParams_->headDim / innerSplitParams_->dBaseSize));
    workspaceSize_ = libapiSize_;
    workspaceSize_ += static_cast<uint64_t>(workspaceParams_->mm1KvResSize) * maxGroupNum * MM1_RES_ELEM_SIZE *
                      workspaceParams_->dbWorkspaceRatio;
    workspaceSize_ += static_cast<uint64_t>(workspaceParams_->mm1ScoreResSize) * maxGroupNum * MM1_RES_ELEM_SIZE *
                      workspaceParams_->dbWorkspaceRatio;
    workspaceSize_ += static_cast<uint64_t>(workspaceParams_->vec1TailCacheSize) * MM1_RES_ELEM_SIZE *
                      workspaceParams_->dbWorkspaceRatio * 2; // 2 kv和score
    workspaceSize_ += static_cast<uint64_t>(workspaceParams_->tempStateCacheSize) * maxGroupNum *
                      TEMP_STATE_CACHE_ELEM_SIZE * workspaceParams_->dbWorkspaceRatio;
    // 上面这段是 ring 模式的 state 写暂存区（tempStateCacheGm）：每组 mBaseSize 行、
    // 行宽 2*headDim，nSize*dbWorkspaceRatio=4 >= 2*coff，够放下 2*coff*headDim。

    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }

    OP_LOGI(opName_.c_str(), "Tiling info: workspaceSize_ = %zu", workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckEmptyTensor() const
{
    if ((context_->layout == LayoutType::LAYOUT_BSH &&
         context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) == 0) ||
        (context_->layout == LayoutType::LAYOUT_BSH &&
         context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1) == 0) ||
        (context_->layout == LayoutType::LAYOUT_TH &&
         context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) == 0)) {
        context_->templateId = TemplateId::EMPTY_X;
    } else {
        if (context_->x.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->wkv.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->wgate.shape->GetStorageShape().GetShapeSize() == 0 ||
            context_->stateCache.shape->GetStorageShape().GetShapeSize() == 0 ||
            (context_->hasApe && context_->ape.shape->GetStorageShape().GetShapeSize() == 0) ||
            context_->stateBlockTable.shape->GetStorageShape().GetShapeSize() == 0) {
            std::string emptyParaName = X_NAME;
            if (context_->wkv.shape->GetStorageShape().GetShapeSize() == 0) {
                emptyParaName = WKV_NAME;
            } else if (context_->wgate.shape->GetStorageShape().GetShapeSize() == 0) {
                emptyParaName = WGATE_NAME;
            } else if (context_->stateCache.shape->GetStorageShape().GetShapeSize() == 0) {
                emptyParaName = STATE_CACHE_NAME;
            } else if (context_->hasApe && context_->ape.shape->GetStorageShape().GetShapeSize() == 0) {
                emptyParaName = APE_NAME;
            } else if (context_->stateBlockTable.shape->GetStorageShape().GetShapeSize() == 0) {
                emptyParaName = STATE_BLOCK_TABLE_NAME;
            }
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName_.c_str(), emptyParaName, "0",
                emptyParaName + " shape size is 0, only x dim B or S (BSH) / T (TH) supports to be 0");
            return ge::GRAPH_FAILED;
        }
        context_->templateId = TemplateId::NORMAL;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::RunBigKernelTiling(CompressorTilingData* tilingData)
{
    this->baseParams_ = &tilingData->baseParams;
    this->pageAttentionParams_ = &tilingData->pageAttentionParams;
    this->innerSplitParams_ = &tilingData->innerSplitParams;
    this->workspaceParams_ = &tilingData->workspaceParams;
    using StatusFunction = std::function<ge::graphStatus()>;
    std::vector<StatusFunction> requiredTilingFuncs{
        std::bind(&CompressorTiling::GetNpuInfo, this),
        std::bind(&CompressorTiling::CheckAttrs, this),
        std::bind(&CompressorTiling::SetAttrInfo, this),
        std::bind(&CompressorTiling::CheckRequiredParaExistence, this),
        std::bind(&CompressorTiling::CheckEmptyTensor, this),
        std::bind(&CompressorTiling::CheckSinglePara, this),
        std::bind(&CompressorTiling::SetBaseInfo, this),
        std::bind(&CompressorTiling::SetPageAttentionInfo, this),
        std::bind(&CompressorTiling::CheckMultiParaConsistency, this),
        std::bind(&CompressorTiling::SetTemplateId, this),
        std::bind(&CompressorTiling::SetInnerSplitInfo, this),
        std::bind(&CompressorTiling::CheckBlockDimConstrain, this),
        std::bind(&CompressorTiling::SetWorkSpaceInfo, this),
    };
    for (const auto& func : requiredTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    if (context_->templateId == TemplateId::EMPTY_X) {
        workspaceSize_ = libapiSize_;
        if (context_->workSpaces) {
            context_->workSpaces[0] = workspaceSize_;
        }
        GenTilingKey();
        context_->blockDim = 1U;
        return ge::GRAPH_SUCCESS;
    }
    std::vector<StatusFunction> optionalTilingFuncs{std::bind(&CompressorTiling::CalcWorkSpace, this),
                                                    std::bind(&CompressorTiling::GenTilingKey, this)};
    for (const auto& func : optionalTilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    context_->blockDim = baseParams_->usedCoreNum;

    OP_LOGI(opName_.c_str(), "run big kernel");

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::GenTilingKey() const
{
    // 0:BF16, 1:FP16
    uint8_t dtype = 0;
    // 0: BSH 1:TH
    uint8_t layout = 0;
    uint8_t templateId = static_cast<uint8_t>(context_->templateId);
    uint8_t cacheModeVal = static_cast<uint8_t>(cacheMode_);
    uint8_t gradEnabledVal = static_cast<uint8_t>(gradEnabled_ ? 1 : 0);
    bool hasApe = context_->hasApe;

    auto xDtype = context_->x.desc->GetDataType();
    if (xDtype == ge::DT_BF16) {
        dtype = 0;
    } else if (xDtype == ge::DT_FLOAT16) {
        dtype = 1;
    }
    auto xDimNum = context_->x.shape->GetStorageShape().GetDimNum();
    if (xDimNum == COMPRESSOR_DIM_NUM_3) {
        layout = 0;
    } else {
        layout = 1;
    }

    context_->tilingKey = GET_TPL_TILING_KEY(layout, dtype, coff_, cacheModeVal, templateId, gradEnabledVal, hasApe);
    OP_LOGI(opName_.c_str(),
            "dtype:%hhu layout:%hhu coff:%hhu, cacheMode:%u, template_id:%hhu grad_enabled:%hhu has_ape:%d", dtype,
            layout, coff_, cacheModeVal, templateId, gradEnabledVal, static_cast<int32_t>(hasApe));
    OP_LOGI(opName_.c_str(), "tilingKey:%llu", context_->tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckAttrs() const
{
    OP_CHECK_IF(context_->cmpRatio > MAX_CMPRATIO_SIZE || context_->cmpRatio < MIN_CMPRATIO_SIZE,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName_.c_str(), CMP_RATIO_NAME, std::to_string(context_->cmpRatio),
                    std::string(CMP_RATIO_NAME) + " should be within [" + std::to_string(MIN_CMPRATIO_SIZE) + ", " +
                        std::to_string(MAX_CMPRATIO_SIZE) + "]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(std::find(COFF.begin(), COFF.end(), context_->coff) == COFF.end(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), COFF_NAME, std::to_string(context_->coff),
                                                      std::string(COFF_NAME) + " should be 1 or 2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        std::find(CACHE_MODE.begin(), CACHE_MODE.end(), context_->cacheMode) == CACHE_MODE.end(),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_.c_str(), CACHE_MODE_NAME, std::to_string(context_->cacheMode),
                                              std::string(CACHE_MODE_NAME) + " should be 1 or 2"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSinglePara() const
{
    // cu_seqlens 放在 state_cache 之前：后者需要由 cu_seqlens 首维推导 batchSize
    if (ge::GRAPH_SUCCESS != CheckSingleParaX() || ge::GRAPH_SUCCESS != CheckSingleParaCuSeqlens() ||
        ge::GRAPH_SUCCESS != CheckSingleParaWkv() || ge::GRAPH_SUCCESS != CheckSingleParaWgate() ||
        ge::GRAPH_SUCCESS != CheckSingleParaStateCache() || ge::GRAPH_SUCCESS != CheckSingleParaApe() ||
        ge::GRAPH_SUCCESS != CheckSingleParaStateBlockTable() || ge::GRAPH_SUCCESS != CheckSingleParaSeqused() ||
        ge::GRAPH_SUCCESS != CheckSingleParaStartPos() || ge::GRAPH_SUCCESS != CheckSingleParaCmpKv() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSoftmaxScore() || ge::GRAPH_SUCCESS != CheckSingleParaKv()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckDimNumInLayoutSupport(const std::string& layout, const gert::StorageShape* shape,
                                                             const std::string& name) const
{
    const auto& dimIt = LAYOUT_DIM_MAP.find(layout);
    OP_CHECK_IF(
        shape->GetStorageShape().GetDimNum() != dimIt->second,
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName_.c_str(), name, std::to_string(shape->GetStorageShape().GetDimNum()),
                                     std::to_string(dimIt->second)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckDtypeSupport(const gert::CompileTimeTensorDesc* desc,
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
            LogErrorDtypeSupport(expectDtypeList, desc->GetDataType(), name), return ge::GRAPH_FAILED);
        // 本算子仅支持 ND 格式
        const ge::Format format = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
        OP_CHECK_IF(format != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(opName_.c_str(), name, std::string(ge::GetFormatName(format)),
                                               ge::GetFormatName(ge::FORMAT_ND)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

void CompressorTiling::LogErrorDtypeSupport(const std::vector<ge::DataType>& expectDtypeList,
                                            const ge::DataType& actualDtype, const std::string& name) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectDtypeList.size(); ++i) {
        oss << TypeUtils::DataTypeToSerialString(expectDtypeList[i]);
        if (i < expectDtypeList.size() - 1) {
            oss << ", ";
        }
    }
    OP_LOGE_FOR_INVALID_DTYPE(opName_.c_str(), name, TypeUtils::DataTypeToSerialString(actualDtype), oss.str());
}

ge::graphStatus CompressorTiling::CheckDimNumSupport(const gert::StorageShape* shape, const std::string& name) const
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

ge::graphStatus CompressorTiling::CheckSingleParaX() const
{
    const auto layout = LayoutTypeToStr(context_->layout);
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->x.desc, X_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->x.shape, X_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumInLayoutSupport(layout, context_->x.shape, X_NAME)) {
        return ge::GRAPH_FAILED;
    }
    const auto& xShape = context_->x.shape->GetStorageShape();
    if (context_->layout == LayoutType::LAYOUT_BSH) {
        const int64_t batchSize = xShape.GetDim(COMPRESSOR_DIM_INDEX_0);
        OP_CHECK_IF(batchSize < 0 || batchSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 0=" + std::to_string(batchSize),
                                                          "B should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
        const int64_t seqSize = xShape.GetDim(COMPRESSOR_DIM_INDEX_1);
        OP_CHECK_IF(seqSize < 0 || seqSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 1=" + std::to_string(seqSize),
                                                          "S should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
    } else {
        const int64_t tokenSize = xShape.GetDim(COMPRESSOR_DIM_INDEX_0);
        OP_CHECK_IF(tokenSize < 0 || tokenSize > UINT32_MAX,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), X_NAME, "dim 0=" + std::to_string(tokenSize),
                                                          "T should be within [0, " + std::to_string(UINT32_MAX) + "]"),
                    return ge::GRAPH_FAILED);
    }
    const size_t hiddenIdx = xShape.GetDimNum() - 1;
    const int64_t hiddenSize = xShape.GetDim(hiddenIdx);
    OP_CHECK_IF(
        hiddenSize > MAX_HIDDEN_SIZE || hiddenSize < MIN_HIDDEN_SIZE || hiddenSize % ALIGN_FACTOR_HIDDEN_SIZE != 0,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            opName_.c_str(), X_NAME, "dim " + std::to_string(hiddenIdx) + "=" + std::to_string(hiddenSize),
            "hiddenSize (x dim" + std::to_string(hiddenIdx) + ") should be within [" + std::to_string(MIN_HIDDEN_SIZE) +
                ", " + std::to_string(MAX_HIDDEN_SIZE) + "] and be 512-aligned"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaWkv() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->wkv.desc, WKV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->wkv.shape, WKV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t headDim = context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) / coff_;
    OP_CHECK_IF(std::find(HEAD_DIM.begin(), HEAD_DIM.end(), headDim) == HEAD_DIM.end(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName_.c_str(), WKV_NAME,
                    "dim " + std::to_string(COMPRESSOR_DIM_INDEX_0) + "=" +
                        std::to_string(context_->wkv.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0)),
                    "headDim (wkv dim0 / coff) should be " + std::to_string(HEAD_DIM[0]) + " or " +
                        std::to_string(HEAD_DIM[1])),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaWgate() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->wgate.desc, WGATE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->wgate.shape, WGATE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaStateCache() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->stateCache.desc, STATE_CACHE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->stateCache.shape, STATE_CACHE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t blockSize = context_->stateCache.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_1);
    OP_CHECK_IF(
        blockSize > MAX_BLOCK_SIZE || blockSize < MIN_BLOCK_SIZE,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), STATE_CACHE_NAME, "dim 1=" + std::to_string(blockSize),
                                              "state_cache dim 1 should be within [" + std::to_string(MIN_BLOCK_SIZE) +
                                                  ", " + std::to_string(MAX_BLOCK_SIZE) + "]"),
        return ge::GRAPH_FAILED);
    if (static_cast<uint8_t>(cacheMode_) == static_cast<uint8_t>(CACHE_MODE::RING_BUFFER)) {
        // 不传 ape（V2 接口）时 state 刷新窗口为末尾 min(seqUsed, block_size) 个 token；
        // state 读回最多 coff*cmpRatio-1 行，block_size 小于该值时环形槽位无法容纳读窗口。
        if (!context_->hasApe) {
            const uint64_t minBlockSize = static_cast<uint64_t>(coff_) * static_cast<uint64_t>(cmpRatio_) - 1U;
            OP_CHECK_IF(static_cast<uint64_t>(blockSize) < minBlockSize,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            opName_.c_str(), STATE_CACHE_NAME, "dim 1=" + std::to_string(blockSize),
                            "when cacheMode is RING_BUFFER and ape is not provided, state_cache dim 1 should be >= "
                            "coff*cmpRatio-1(" +
                                std::to_string(minBlockSize) + ")"),
                        return ge::GRAPH_FAILED);
        }
        const int64_t blockNum = context_->stateCache.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0);
        const int64_t batchSize = context_->x.shape->GetStorageShape().GetDimNum() == COMPRESSOR_DIM_NUM_3 ?
                                      context_->x.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) :
                                      context_->cuSeqlens.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0) - 1;
        OP_CHECK_IF(blockNum < batchSize,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName_.c_str(), STATE_CACHE_NAME, "dim 0=" + std::to_string(blockNum),
                        "when cacheMode is " + std::to_string(static_cast<uint8_t>(CACHE_MODE::RING_BUFFER)) +
                            ", state_cache dim 0 should not be less than batchSize(" + std::to_string(batchSize) + ")"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            context_->stateBlockTable.shape->GetStorageShape().GetDimNum() != COMPRESSOR_DIM_NUM_1,
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName_.c_str(), "state_block_table",
                                         std::to_string(context_->stateBlockTable.shape->GetStorageShape().GetDimNum()),
                                         std::to_string(COMPRESSOR_DIM_NUM_1)),
            return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(
            context_->stateBlockTable.shape->GetStorageShape().GetDimNum() != COMPRESSOR_DIM_NUM_2,
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName_.c_str(), "state_block_table",
                                         std::to_string(context_->stateBlockTable.shape->GetStorageShape().GetDimNum()),
                                         std::to_string(COMPRESSOR_DIM_NUM_2)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaApe() const
{
    if (!context_->hasApe) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->ape.desc, APE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->ape.shape, APE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaStateBlockTable() const
{
    if (context_->stateBlockTable.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->stateBlockTable.desc, STATE_BLOCK_TABLE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->stateBlockTable.shape, STATE_BLOCK_TABLE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaCuSeqlens() const
{
    if (context_->cuSeqlens.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->cuSeqlens.desc, CU_SEQLENS_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->cuSeqlens.shape, CU_SEQLENS_NAME)) {
        return ge::GRAPH_FAILED;
    }
    // cuSeqlens 首维等于 batchSize + 1，因此不可能为 0：为 0 时 batchSize = 首维 - 1 会下溢，
    // 后续 state_block_table / seqused / start_pos 的 batchSize 一致性校验会报出与入参无关的错误，故在此提前拦截
    const int64_t cuSeqlensDim0 = context_->cuSeqlens.shape->GetStorageShape().GetDim(COMPRESSOR_DIM_INDEX_0);
    OP_CHECK_IF(cuSeqlensDim0 < CU_SEQLENS_MIN_DIM0 || cuSeqlensDim0 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName_.c_str(), CU_SEQLENS_NAME, "dim 0=" + std::to_string(cuSeqlensDim0),
                    std::string(CU_SEQLENS_NAME) + " dim 0 should be equal to batchSize+1, therefore not less than " +
                        std::to_string(CU_SEQLENS_MIN_DIM0) + " and within the uint32 range"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaSeqused() const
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

ge::graphStatus CompressorTiling::CheckSingleParaStartPos() const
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

ge::graphStatus CompressorTiling::CheckSingleParaCmpKv() const
{
    if (context_->cmpKv.desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->cmpKv.desc, CMP_KV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->cmpKv.shape, CMP_KV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaSoftmaxScore() const
{
    if (!gradEnabled_) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->softmaxScore.desc, SOFTMAX_SCORE_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->softmaxScore.shape, SOFTMAX_SCORE_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckSingleParaKv() const
{
    if (!gradEnabled_) {
        return ge::GRAPH_SUCCESS;
    }
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(context_->kv.desc, KV_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(context_->kv.shape, KV_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckRequiredParaExistence() const
{
    if (CheckRequiredInOutExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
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

// ── 辅助函数：按列表批量检查 tensor ──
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

ge::graphStatus CompressorTiling::CheckRequiredInOutExistence() const
{
    const TensorCheckItem requiredTensors[] = {
        {"x", context_->x.desc, context_->x.shape},
        {"wkv", context_->wkv.desc, context_->wkv.shape},
        {"wgate", context_->wgate.desc, context_->wgate.shape},
        {"stateCache", context_->stateCache.desc, context_->stateCache.shape},
        {"stateBlockTable", context_->stateBlockTable.desc, context_->stateBlockTable.shape},
        {"cmpKv", context_->cmpKv.desc, context_->cmpKv.shape},
        {"softmaxScore", context_->softmaxScore.desc, context_->softmaxScore.shape},
        {"kv", context_->kv.desc, context_->kv.shape},
    };
    if (CheckTensorList(opName_.c_str(), requiredTensors, sizeof(requiredTensors) / sizeof(requiredTensors[0])) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // cuSeqlens 特殊校验：TH 布局必须非空，BSH 布局必须为空
    if (context_->layout == LayoutType::LAYOUT_TH) {
        OP_CHECK_IF(context_->cuSeqlens.desc == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "cu_seqlens should not be nullptr in TH layout"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(context_->cuSeqlens.shape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "cu_seqlens should not be nullptr in TH layout"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(context_->cuSeqlens.desc != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "cu_seqlens must be nullptr in BSH layout"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(context_->cuSeqlens.shape != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_.c_str(), "cu_seqlens",
                                                             "cu_seqlens must be nullptr in BSH layout"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::SetAttrInfo()
{
    coff_ = static_cast<uint8_t>(context_->coff);
    cmpRatio_ = static_cast<int32_t>(context_->cmpRatio);
    cacheMode_ = static_cast<int32_t>(context_->cacheMode);
    stateCacheStrideDim0_ = static_cast<uint64_t>(context_->stateCacheStrideDim0);
    gradEnabled_ = context_->gradEnabled;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckShapeConsistency() const
{
    const uint64_t coffD = static_cast<uint64_t>(coff_) * baseParams_->headDim;
    // 期望值表：遍历比对，不再手写 || 长链
    std::vector<DimExpectation> expectList{
        {STATE_BLOCK_TABLE_NAME, context_->stateBlockTable.shape, COMPRESSOR_DIM_INDEX_0, baseParams_->batchSize,
         "batchSize"},
        {CU_SEQLENS_NAME, context_->cuSeqlens.shape, COMPRESSOR_DIM_INDEX_0,
         static_cast<uint64_t>(baseParams_->batchSize) + 1U, "batchSize+1"},
        {SEQUSED_NAME, context_->seqUsed.shape, COMPRESSOR_DIM_INDEX_0, baseParams_->batchSize, "batchSize"},
        {START_POS_NAME, context_->startPos.shape, COMPRESSOR_DIM_INDEX_0, baseParams_->batchSize, "batchSize"},
        {WKV_NAME, context_->wkv.shape, COMPRESSOR_DIM_INDEX_1, baseParams_->hiddenSize, "x hiddenSize"},
        {WGATE_NAME, context_->wgate.shape, COMPRESSOR_DIM_INDEX_1, baseParams_->hiddenSize, "x hiddenSize"},
        {WKV_NAME, context_->wkv.shape, COMPRESSOR_DIM_INDEX_0, coffD, "coff*headDim"},
        {WGATE_NAME, context_->wgate.shape, COMPRESSOR_DIM_INDEX_0, coffD, "coff*headDim"},
        {STATE_CACHE_NAME, context_->stateCache.shape, COMPRESSOR_DIM_INDEX_2,
         static_cast<uint64_t>(STATE_CACHE_NUM) * coffD, "2*coff*headDim"},
        {APE_NAME, context_->ape.shape, COMPRESSOR_DIM_INDEX_1, coffD, "coff*headDim"},
        {APE_NAME, context_->ape.shape, COMPRESSOR_DIM_INDEX_0, static_cast<uint64_t>(baseParams_->cmpRatio),
         CMP_RATIO_NAME},
    };
    if (static_cast<uint8_t>(cacheMode_) == static_cast<uint8_t>(CACHE_MODE::LINEAR_BUFFER)) {
        expectList.push_back({STATE_CACHE_NAME, context_->stateCache.shape, COMPRESSOR_DIM_INDEX_0,
                              pageAttentionParams_->blockNum, "blockNum"});
        expectList.push_back({STATE_CACHE_NAME, context_->stateCache.shape, COMPRESSOR_DIM_INDEX_1,
                              pageAttentionParams_->blockSize, "blockSize"});
    }

    // 输出 tensor 维度：Sr 为压缩块数（BSH: ceil(seqSize/cmpRatio)；TH: min(T, T/cmpRatio + batchSize)），
    // compressDim = coff*cmpRatio，headDim = wkv.dim0/coff（即 baseParams_->headDim）
    const uint64_t compressDim = static_cast<uint64_t>(coff_) * baseParams_->cmpRatio;
    const uint64_t headDimExpect = baseParams_->headDim;
    const uint64_t batchSizeExpect = baseParams_->batchSize;
    uint64_t srExpect = 0;
    if (context_->layout == LayoutType::LAYOUT_BSH) {
        srExpect = (static_cast<uint64_t>(baseParams_->seqSize) + baseParams_->cmpRatio - 1U) / baseParams_->cmpRatio;
        expectList.push_back(
            {CMP_KV_NAME, context_->cmpKv.shape, COMPRESSOR_DIM_INDEX_0, batchSizeExpect, "batchSize"});
        expectList.push_back(
            {CMP_KV_NAME, context_->cmpKv.shape, COMPRESSOR_DIM_INDEX_1, srExpect, "ceil(seqSize/cmpRatio)"});
        expectList.push_back({CMP_KV_NAME, context_->cmpKv.shape, COMPRESSOR_DIM_INDEX_2, headDimExpect, "headDim"});
        if (gradEnabled_) {
            expectList.push_back({SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_0,
                                  batchSizeExpect, "batchSize"});
            expectList.push_back({SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_1, srExpect,
                                  "ceil(seqSize/cmpRatio)"});
            expectList.push_back({SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_2, compressDim,
                                  "coff*cmpRatio"});
            expectList.push_back(
                {SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_3, headDimExpect, "headDim"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_0, batchSizeExpect, "batchSize"});
            expectList.push_back(
                {KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_1, srExpect, "ceil(seqSize/cmpRatio)"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_2, compressDim, "coff*cmpRatio"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_3, headDimExpect, "headDim"});
        }
    } else {
        const uint64_t tokenSize = baseParams_->tokenSize;
        srExpect = std::min(tokenSize, tokenSize / baseParams_->cmpRatio + batchSizeExpect);
        expectList.push_back({CMP_KV_NAME, context_->cmpKv.shape, COMPRESSOR_DIM_INDEX_0, srExpect,
                              "min(tokenSize, tokenSize/cmpRatio+batchSize)"});
        expectList.push_back({CMP_KV_NAME, context_->cmpKv.shape, COMPRESSOR_DIM_INDEX_1, headDimExpect, "headDim"});
        if (gradEnabled_) {
            expectList.push_back({SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_0, srExpect,
                                  "min(tokenSize, tokenSize/cmpRatio+batchSize)"});
            expectList.push_back({SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_1, compressDim,
                                  "coff*cmpRatio"});
            expectList.push_back(
                {SOFTMAX_SCORE_NAME, context_->softmaxScore.shape, COMPRESSOR_DIM_INDEX_2, headDimExpect, "headDim"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_0, srExpect,
                                  "min(tokenSize, tokenSize/cmpRatio+batchSize)"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_1, compressDim, "coff*cmpRatio"});
            expectList.push_back({KV_NAME, context_->kv.shape, COMPRESSOR_DIM_INDEX_2, headDimExpect, "headDim"});
        }
    }

    for (const auto& expect : expectList) {
        if (expect.shape == nullptr) {
            continue;
        }
        const uint64_t actual = static_cast<uint64_t>(expect.shape->GetStorageShape().GetDim(expect.dimIdx));
        OP_CHECK_IF(
            actual != expect.value,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName_.c_str(), expect.name, "dim " + std::to_string(expect.dimIdx) + "=" + std::to_string(actual),
                std::string(expect.name) + " dim " + std::to_string(expect.dimIdx) + " should be equal to " +
                    expect.expectName + ": " + std::to_string(expect.value)),
            return ge::GRAPH_FAILED);
    }

    const int64_t minStateCacheStrideDim0 =
        static_cast<int64_t>(pageAttentionParams_->blockSize) * STATE_CACHE_NUM * coff_ * baseParams_->headDim;
    OP_CHECK_IF(context_->stateCacheStrideDim0 < minStateCacheStrideDim0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName_.c_str(), STATE_CACHE_STRIDE_DIM0_NAME, std::to_string(context_->stateCacheStrideDim0),
                    std::string(STATE_CACHE_STRIDE_DIM0_NAME) + " should not be less than blockSize*2*coff*headDim: " +
                        std::to_string(minStateCacheStrideDim0)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckDtypeConsistencyX(const gert::CompileTimeTensorDesc* desc,
                                                         const std::string& name) const
{
    const auto actualDtype = desc->GetDataType();
    OP_CHECK_IF(actualDtype != context_->dtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName_.c_str(), name, TypeUtils::DataTypeToSerialString(actualDtype),
                    name + " should be the same as x: " + TypeUtils::DataTypeToSerialString(context_->dtype)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckDtypeConsistency() const
{
    if (CheckDtypeConsistencyX(context_->wkv.desc, WKV_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->wgate.desc, WGATE_NAME) != ge::GRAPH_SUCCESS ||
        CheckDtypeConsistencyX(context_->cmpKv.desc, CMP_KV_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckDimNumConsistency() const
{
    auto xDimNum = context_->x.shape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(
        xDimNum != context_->cmpKv.shape->GetStorageShape().GetDimNum(),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName_.c_str(), "cmp_kv, x",
            std::to_string(context_->cmpKv.shape->GetStorageShape().GetDimNum()) + ", " + std::to_string(xDimNum),
            "dim num of cmp_kv should be equal to x"),
        return ge::GRAPH_FAILED);

    if (gradEnabled_) {
        const auto softmaxScoreDimNum = context_->softmaxScore.shape->GetStorageShape().GetDimNum();
        OP_CHECK_IF(softmaxScoreDimNum != xDimNum + 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        opName_.c_str(), "softmax_score, x",
                        std::to_string(softmaxScoreDimNum) + ", " + std::to_string(xDimNum),
                        "dim num of softmax_score should be equal to x dim + 1"),
                    return ge::GRAPH_FAILED);
        const auto kvDimNum = context_->kv.shape->GetStorageShape().GetDimNum();
        OP_CHECK_IF(kvDimNum != xDimNum + 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(opName_.c_str(), "kv, x",
                                                              std::to_string(kvDimNum) + ", " + std::to_string(xDimNum),
                                                              "dim num of kv should be equal to x dim + 1"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckBlockDimConstrain() const
{
    uint32_t minBlockNum = baseParams_->headDim / 64; // 64 is the largest dBaseSize
    if (context_->templateId == TemplateId::FULL_LOAD) {
        uint32_t dBaseNum = baseParams_->headDim / innerSplitParams_->dBaseSize;
        minBlockNum = std::max(minBlockNum, dBaseNum * baseParams_->mGroupNum);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CompressorTiling::CheckMultiParaConsistency() const
{
    if (CheckShapeConsistency() != ge::GRAPH_SUCCESS || CheckDtypeConsistency() != ge::GRAPH_SUCCESS ||
        CheckDimNumConsistency() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

CMP_EXTERN_C ge::graphStatus TilingCompressorArch92(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("Compressor", "context", "is nullptr"),
                return ge::GRAPH_FAILED);

    const char* opName = context->GetNodeName();
    OP_CHECK_IF(opName == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("Compressor", "opName", "got from TilingContext is nullptr"),
                return ge::GRAPH_FAILED);

    OP_LOGI(opName, "getting tiling");

    CompressorContext compressorContext{};
    CompressorTiling compressorTiling(&compressorContext, opName);
    if (compressorTiling.ConvertContext(*context, compressorContext) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(opName, "error occurred while converting tilingContext to tiling context");
        return ge::GRAPH_FAILED;
    }
    CompressorTilingData* tilingData = context->GetTilingData<CompressorTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "tilingData", "tilingData is nullptr"),
                return ge::GRAPH_FAILED);
    // 使用SyncAll，需要设置为batchmode模式，所有核同时启动，否则多流方式下执行可能会卡死
    context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    if (compressorTiling.RunBigKernelTiling(tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(compressorContext.tilingKey);
    context->SetBlockDim(compressorContext.blockDim);
    OP_LOGI(opName, "block dim: %u.", compressorContext.blockDim);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
