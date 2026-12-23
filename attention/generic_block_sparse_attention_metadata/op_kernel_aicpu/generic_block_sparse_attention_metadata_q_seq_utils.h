/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_Q_SEQ_UTILS_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_Q_SEQ_UTILS_H

#include <algorithm>
#include <atomic>
#include <cstdint>
#include "generic_block_sparse_attention_metadata_scheduler.h"
#include "../../generic_block_sparse_attention/op_kernel/gbsa_sparse_kv_geometry.hpp"

namespace aicpu {
namespace generic_block_sparse_attention_metadata {

struct SequenceLengths {
    const int64_t* cuQ;
    const int32_t* usedQ;
    const int64_t* cuKv;
    const int32_t* usedKv;
};

// Check the token limit before grouping. The scheduler uses Q units, but workspace sizing uses tokens.
inline bool BuildSequenceLayout(const SequenceLengths& seq, int64_t maxQTokens, ScheduleInput& input)
{
    const bool tnd = seq.cuQ != nullptr;
    const bool isUnion = input.maskType == GbsaSchedule::MASK_UNION;
    if ((tnd && seq.cuQ[0] != 0) || (seq.cuKv != nullptr && seq.cuKv[0] != 0) ||
        (seq.cuKv == nullptr && seq.usedKv == nullptr)) {
        return false;
    }

    const size_t batch = static_cast<size_t>(input.batchSize);
    input.maxSingleBatchQ = tnd ? seq.cuQ[batch] : maxQTokens;
    input.maxQSeqLen = isUnion && maxQTokens > 0 ? CeilDiv(maxQTokens, input.blockShapeX) : maxQTokens;
    input.qSeqLens.resize(batch);
    input.kvSeqLens.resize(batch);
    // Union sparse rows are tightly packed, so their physical offsets are the logical group prefix.
    input.qStorageBlockStarts.resize(isUnion ? 0U : batch);
    for (size_t b = 0; b < batch; ++b) {
        if ((tnd && seq.cuQ[b + 1] < seq.cuQ[b]) || (seq.cuKv != nullptr && seq.cuKv[b + 1] < seq.cuKv[b])) {
            return false;
        }
        const int64_t storageQ = tnd ? seq.cuQ[b + 1] - seq.cuQ[b] : maxQTokens;
        const int64_t actualQ = seq.usedQ != nullptr ? seq.usedQ[b] : storageQ;
        if (actualQ < 0 || actualQ > storageQ || (tnd && maxQTokens > 0 && actualQ > maxQTokens)) {
            return false;
        }
        const int64_t storageKv = seq.cuKv != nullptr ? seq.cuKv[b + 1] - seq.cuKv[b] : 0;
        const int64_t actualKv = seq.usedKv != nullptr ? seq.usedKv[b] : storageKv;
        if (actualKv < 0 || (seq.cuKv != nullptr && actualKv > storageKv)) {
            return false;
        }
        input.kvSeqLens[b] = actualKv;
        input.qSeqLens[b] = isUnion ? CeilDiv(actualQ, input.blockShapeX) : actualQ;
        if (!isUnion) {
            input.qStorageBlockStarts[b] = tnd ? seq.cuQ[b] : static_cast<int64_t>(b) * maxQTokens;
        }
    }
    return isUnion || !tnd || input.maxSingleBatchQ == input.qBlockStorageNum;
}

inline bool GatherLegacyBlockNums(const int32_t* counts, const ScheduleResult& tasks, ScheduleInput& input)
{
    const auto& starts = tasks.qLogicalStarts;
    const auto& storage = input.maskType == GbsaSchedule::MASK_UNION ? starts : input.qStorageBlockStarts;
    input.validBlockNums.resize(static_cast<size_t>(tasks.saTotalTaskNum));
    for (size_t b = 0; b < input.qSeqLens.size(); ++b) {
        for (int64_t row = 0; row < input.qSeqLens[b]; ++row) {
            int64_t residual = 0;
            if (input.residualBlockMode == 1) {
                const int64_t visible =
                    input.maskType == 1 ? input.kvSeqLens[b] - input.qSeqLens[b] + row + 1 : input.kvSeqLens[b];
                residual = visible > 0 && visible % input.blockShapeY != 0;
            }
            for (int64_t head = 0; head < tasks.sparseHeadNum; ++head) {
                const int64_t count = counts[head * input.qBlockStorageNum + storage[b] + row];
                if (count < 0 || count > input.blockIndexStride) {
                    return false;
                }
                input.validBlockNums[(starts[b] + row) * tasks.sparseHeadNum + head] = count + residual;
            }
        }
    }
    return true;
}

inline bool GatherUnifiedBlockNums(const int32_t* counts, const ScheduleResult& tasks, ScheduleInput& input)
{
    constexpr int64_t rowsPerTask = 256;
    const int64_t sparseHeads = tasks.sparseHeadNum;
    const int64_t parallelThreshold = sparseHeads <= 2 ? 8192 : 1024;
    const auto* indices = input.sparseBlockIdx;
    const auto& starts = tasks.qLogicalStarts;
    const bool isUnion = input.maskType == GbsaSchedule::MASK_UNION;
    const auto& storage = isUnion ? starts : input.qStorageBlockStarts;
    const int64_t entries = tasks.saTotalTaskNum;
    input.validBlockNums.resize(static_cast<size_t>(entries));
    std::atomic<bool> failed{false};
    // Physical reads are head-major, while the scheduler consumes logical [q, head] counts.
    const auto scan = [&](int64_t first, int64_t end) {
        while (first < end) {
            const int64_t head = first / starts.back();
            const int64_t logical = first % starts.back();
            const size_t b = std::upper_bound(starts.begin(), starts.end(), logical) - starts.begin() - 1;
            const int64_t row = logical - starts[b];
            const int64_t n = std::min(end - first, starts[b + 1U] - logical);
            const int64_t base = head * input.qBlockStorageNum + storage[b] + row;
            const bool invisibleBatch = input.maskType == 1 && input.kvSeqLens[b] < input.qSeqLens[b];
            for (int64_t i = 0; i < n; ++i) {
                const int64_t count = counts[base + i];
                if (count < 0 || count > input.blockIndexStride) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (isUnion) {
                    int64_t blocks = 0;
                    if (input.kvSeqLens[b] > 0) {
                        if (count > 0 && indices == nullptr) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        blocks = count;
                    }
                    input.validBlockNums[(logical + i) * sparseHeads + head] = blocks;
                    continue;
                }
                const int64_t visible =
                    input.maskType == 1 ? input.kvSeqLens[b] - input.qSeqLens[b] + row + i + 1 : input.kvSeqLens[b];
                int64_t blocks = 0;
                if (!invisibleBatch && visible > 0) {
                    if ((count > 0 && indices == nullptr) ||
                        (input.residualBlockMode == 1 && count > visible / input.blockShapeY)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (input.residualBlockMode == 1) {
                        blocks = count + (visible % input.blockShapeY != 0);
                    } else {
                        constexpr int64_t ahead = 4;
                        if (indices != nullptr && i + ahead < n) {
                            const int64_t next = base + i + ahead;
                            const int64_t nextCount = counts[next];
                            if (nextCount > 0 && nextCount <= input.blockIndexStride) {
                                __builtin_prefetch(indices + next * input.blockIndexStride + (nextCount - 1), 0, 0);
                            }
                        }
                        if (count != 0) {
                            blocks = GbsaSparseGeometry::VisibleBlockCount(
                                indices + (base + i) * input.blockIndexStride, count, input.blockShapeY, visible);
                        }
                    }
                }
                input.validBlockNums[(logical + i) * sparseHeads + head] = blocks;
            }
            first += n;
        }
    };
    if (entries < parallelThreshold) {
        scan(0, entries);
    } else {
        RunParallelFor(input.parallelFor, entries, rowsPerTask, scan);
    }
    return !failed.load(std::memory_order_relaxed);
}

// Build the logical Q prefix once, before reading counts from the physical sparse storage.
inline BSAScheduleStatus BuildSchedule(ScheduleInput& input, const int32_t* counts, ScheduleResult& result)
{
    const auto status = BuildSaTaskInfo(input, result);
    if (status != BSAScheduleStatus::BSA_SUCCESS) {
        return status;
    }
    if (result.sparseHeadNum >
        PTRDIFF_MAX / static_cast<int64_t>(sizeof(int32_t)) / input.blockIndexStride / input.qBlockStorageNum) {
        return BSAScheduleStatus::BSA_OVERFLOW;
    }
    const bool unified = GbsaSchedule::UsesUnifiedSections(input.quantType, input.maskType, input.arch);
    const bool valid =
        unified ? GatherUnifiedBlockNums(counts, result, input) : GatherLegacyBlockNums(counts, result, input);
    if (!valid) {
        return BSAScheduleStatus::BSA_INVALID_PARAM;
    }
    return ScheduleTasks(input, result);
}

} // namespace generic_block_sparse_attention_metadata
} // namespace aicpu

#endif // GENERIC_BLOCK_SPARSE_ATTENTION_METADATA_Q_SEQ_UTILS_H
