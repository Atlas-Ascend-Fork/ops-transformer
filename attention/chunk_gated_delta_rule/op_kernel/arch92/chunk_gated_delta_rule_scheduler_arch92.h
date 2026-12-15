/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "utils/chunk_gated_delta_rule_context_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {

using namespace AscendC;

// Scheduler 只产出任务，不持有/调用 BasicBlock，也不改写计算层的 Context。
// 调度单位是核组：一个 AIC 与一个 AIV 必须得到相同的任务及顺序。
// 同一 head/value-slice 的所有 chunk 属于一个完整任务，保留状态递推的串行依赖。
template <typename stateType>
class Scheduler {
public:
    __aicore__ inline explicit Scheduler(const KernelContext<stateType>& context)
        : context_(context)
    {
        // The entry MUST declare MIX_AIC_1_1. GetSubBlockNum() is therefore 1 on AIV;
        // normalize with the SDK contract rather than inventing a two-Vec row partition.
        if ASCEND_IS_AIC {
            nextWork_ = static_cast<uint32_t>(GetBlockIdx());
        } else {
            nextWork_ = static_cast<uint32_t>(GetBlockIdx()) / static_cast<uint32_t>(GetSubBlockNum());
        }
        totalWork_ = context.params.batchCount * context.params.nv * context.valueSlices;
        // Valid Host tiling never launches extra groups; keep them idle if a direct caller does.
        if (nextWork_ >= context.params.aiCoreNum) {
            nextWork_ = totalWork_;
        }
    }

    // 当前策略保持循环分配：workId=groupId+n*aiCoreNum。
    // 后续按长度调整整条head的分配/顺序只需替换任务枚举；Block不感知策略。
    __aicore__ inline bool Next(WorkItem& task)
    {
        if (context_.params.aiCoreNum == 0 || nextWork_ >= totalWork_) {
            return false;
        }
        const uint64_t logicalHead = nextWork_ / context_.valueSlices;
        const uint32_t valueSlice = static_cast<uint32_t>(nextWork_ % context_.valueSlices);
        const uint64_t batchId = logicalHead / context_.params.nv;
        // 当前workId单调递增，只累加新经过的batch。若改为乱序调度，必须一起替换此定位逻辑。
        while (scannedBatch_ < batchId) {
            tokenStart_ += SequenceLength(scannedBatch_);
            ++scannedBatch_;
        }
        // 空序列仍产出任务，由Block完成initialState -> finalState复制。
        const uint32_t valueBegin = valueSlice * context_.valueTileRows;
        const uint32_t valueCount = context_.valueSlices == 2 ? context_.valueTileRows : context_.params.dv;
        task = {{batchId, tokenStart_, SequenceLength(batchId), logicalHead - batchId * context_.params.nv},
                valueBegin,
                valueCount};
        // Saturating the final step avoids wrapping the uint64 task ID back to zero.
        nextWork_ =
            totalWork_ - nextWork_ <= context_.params.aiCoreNum ? totalWork_ : nextWork_ + context_.params.aiCoreNum;
        return true;
    }

private:
    __aicore__ inline uint64_t SequenceLength(uint64_t batchId) const
    {
        const int32_t length = context_.params.actualSeqLengths.GetValue(batchId);
        // 接口要求长度非负；防御性地将负值按空序列处理，避免转为uint64后回绕。
        // 任务长度与tokenStart前缀累加必须使用同一规则。
        return length > 0 ? static_cast<uint64_t>(length) : 0;
    }

    const KernelContext<stateType>& context_;
    uint64_t nextWork_;
    uint64_t totalWork_;
    uint64_t scannedBatch_ = 0;
    uint64_t tokenStart_ = 0;
};

} // namespace ChunkGatedDeltaRuleArch92
