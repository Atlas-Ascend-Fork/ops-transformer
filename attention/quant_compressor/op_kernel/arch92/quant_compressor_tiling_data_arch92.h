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
 * \file quant_compressor_tiling_data.h
 * \brief
 */

#ifndef QUANT_COMPRESSOR_TILING_DATA_H
#define QUANT_COMPRESSOR_TILING_DATA_H
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// arch92 覆盖 SoC 的 AIC 最大核数（与 arch22=24、arch35=36 同一写法：编译期字面量）。
// 该值只作为 tiling data 里每核切分参数数组的容量上界，实际使用核数由 host 的
// GetCoreNumAic() 给出，并由 SetBaseInfo 里的 usedCoreNum 上界校验保证不越界。
const uint32_t CMP_MAX_AIC_CORE_NUM = 80;
constexpr uint32_t BATCH_CONSISTENCY = 3;
// arch92 NORMAL 模板: seqSize 不超过该值时 vec 按 batch 分核（与 FULL_LOAD 模板一致），
// 此时轮次需按 batch 收尾（一个 batch 不被切到两轮）
constexpr uint32_t VEC_BATCH_SPLIT_MAX_SEQ_SIZE = 4;

namespace optiling {
struct QuantCompressorSplitCoreParams {
    uint32_t mStart = 0;
    uint32_t mEnd = 0;
    uint32_t nStart = 0;
    uint32_t nEnd = 0;
    uint32_t kStart = 0;
    uint32_t kEnd = 0;
};

// 1. 基础参数结构体
struct QuantCompressorBaseParams {
    uint32_t batchSize = 0;            // batch size（批大小）
    uint32_t seqSize = 0;              // sequence size（kvs大小）
    uint32_t hiddenSize = 0;           // hidden size（隐藏层大小）
    uint32_t tokenSize = 0;            // token size = batchSize * seqSize(token总数：批大小x序列1长度)
    uint32_t headDim = 0;              // head size of kv
    uint32_t cmpRatio = 4;             // Compress ratio
    uint32_t usedCoreNum = 0;          // 使用核数
    uint32_t nSize = 0;                // 控制v2积攒的轮数
    uint64_t stateCacheStrideDim0 = 0; // stateCache第0维的stride
    uint32_t kBaseNum = 0;
    uint32_t kBaseSize = 0;
    uint32_t coreGroupNum = 0;
    uint32_t mGroupNum = 0;
    uint32_t mLoopNum = 0;
    uint32_t batchConsistency = 0;
    uint32_t kSplitLegacy = 0;  // 1: 旧按核组切满K语义
    uint32_t cmpRatioShift = 0; // cmpRatio 为 2 的幂时的右移位数，0 表示非 2 的幂
    // FULL_LOAD vec 侧预计算参数（避免 kernel 内运行期除法和分支）
    uint32_t vecCoreNum = 0;
    uint32_t vecDBaseSize = 0;
    uint32_t vecGroupSize = 0;
    uint32_t vecGroupSizeShift = 0;
    uint32_t vecGroupNum = 0;
    uint32_t vecBatchBase = 0;
    uint32_t vecBatchRem = 0;
    uint32_t fullLoadSingleLoopBatchNum = 0;
    uint32_t fullLoadIsApeFullLoad = 0;
    QuantCompressorSplitCoreParams splitCoreParam[CMP_MAX_AIC_CORE_NUM];
};

struct QuantCompressorPageAttentionParams {
    uint32_t blockNum = 0;
    uint32_t blockSize = 1;
    uint32_t maxBlockNumPerBatch = 1;
};

struct QuantCompressorInnerSplitParams {
    uint32_t mBaseSize = 0;
    uint32_t dBaseSize = 0;
};

struct QuantCompressorWorkspaceParams {
    uint32_t mm1KvResSize = 0;
    uint32_t mm1ScoreResSize = 0;
    uint32_t vec1TailCacheSize = 0;
    uint32_t dbWorkspaceRatio = 1;
};

struct QuantCompressorTilingData {
    QuantCompressorBaseParams baseParams;
    QuantCompressorPageAttentionParams pageAttentionParams;
    QuantCompressorInnerSplitParams innerSplitParams;
    QuantCompressorWorkspaceParams workspaceParams;
};
} // namespace optiling

#endif // QUANT_COMPRESSOR_TILING_DATA_H
