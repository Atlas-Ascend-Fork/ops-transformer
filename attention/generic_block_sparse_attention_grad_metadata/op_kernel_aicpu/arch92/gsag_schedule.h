/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GSAG_METADATA_SCHEDULE_ARCH92_H
#define GSAG_METADATA_SCHEDULE_ARCH92_H

#include <algorithm>
#include "../../../generic_block_sparse_attention_grad/op_kernel/arch92/gsag_metadata_layout.h"

namespace gsag {
namespace arch92 {
struct ScheduleInput {
    int32_t batch;
    int32_t kvHeads;
    int32_t blocks;
    int32_t indexCapacity;
    int32_t blockSize;
    int32_t groups;
    int32_t cores;
    const int32_t* counts;
    const int32_t* qLengths;
    const int32_t* kvLengths;
};

inline int64_t CountIndex(const ScheduleInput& input, int32_t b, int32_t n, int32_t j)
{
    return (static_cast<int64_t>(b) * input.kvHeads + n) * input.blocks + j;
}

// The device packs G heads for each selected Q token into the M dimension.
inline int64_t TaskCost(int32_t count, int32_t groups)
{
    return 1 + (static_cast<int64_t>(count) * groups - 1) / BASE_M;
}

inline bool WriteSchedule(const ScheduleInput& input, int32_t* output, int64_t capacity)
{
    const int64_t required = RequiredWords(input.batch, input.kvHeads, input.blocks, input.blockSize, input.cores);
    if (required < 0 || capacity < required || output == nullptr || input.groups <= 0 || input.groups > 128 ||
        input.indexCapacity <= 0 || input.counts == nullptr || input.qLengths == nullptr ||
        input.kvLengths == nullptr) {
        return false;
    }
    std::fill_n(output, capacity, 0);
    int32_t* starts = output + HEADER_WORDS;
    int32_t* ends = starts + input.cores;
    int32_t* tasks = ends + input.cores;
    int32_t numTasks = 0;
    int32_t maxCount = 0;
    int64_t totalCost = 0;
    for (int32_t b = 0; b < input.batch; ++b) {
        const int64_t kvLength = input.kvLengths[b];
        if (kvLength < 0 || kvLength > static_cast<int64_t>(input.blocks) * input.blockSize || input.qLengths[b] < 0) {
            return false;
        }
        if (input.qLengths[b] == 0) {
            continue;
        }
        const int32_t validBlocks = static_cast<int32_t>((kvLength + input.blockSize - 1) / input.blockSize);
        for (int32_t n = 0; n < input.kvHeads; ++n) {
            for (int32_t j = 0; j < validBlocks; ++j) {
                const int32_t count = input.counts[CountIndex(input, b, n, j)];
                if (count < 0 || count > input.indexCapacity) {
                    return false;
                }
                if (count == 0) {
                    continue;
                }
                maxCount = std::max(maxCount, count);
                const int64_t remaining = kvLength - static_cast<int64_t>(j) * input.blockSize;
                const int64_t length = std::min<int64_t>(remaining, input.blockSize);
                for (int64_t offset = 0; offset < length; offset += BASE_N) {
                    int32_t* task = tasks + static_cast<int64_t>(numTasks++) * TASK_WORDS;
                    task[BATCH] = b;
                    task[KV_HEAD] = n;
                    task[KV_BLOCK] = j;
                    task[KV_OFFSET] = static_cast<int32_t>(offset);
                    totalCost += TaskCost(count, input.groups);
                }
            }
        }
    }

    // Contiguous ranges keep adjacent K/V subtiles together. Reserve at least one task for each remaining core.
    const int32_t used = std::min(input.cores, numTasks);
    int32_t cursor = 0;
    for (int32_t core = 0; core < input.cores; ++core) {
        starts[core] = cursor;
        if (core < used) {
            const int32_t coreBudget = used - core;
            const int64_t target = (totalCost + coreBudget - 1) / coreBudget;
            const int32_t limit = numTasks - (coreBudget - 1);
            int64_t cost = 0;
            while (cursor < limit) {
                const int32_t* task = tasks + static_cast<int64_t>(cursor) * TASK_WORDS;
                const int64_t index = CountIndex(input, task[BATCH], task[KV_HEAD], task[KV_BLOCK]);
                const int64_t next = TaskCost(input.counts[index], input.groups);
                if (cursor > starts[core] && coreBudget > 1 && cost + next > target &&
                    target - cost < cost + next - target) {
                    break;
                }
                cost += next;
                ++cursor;
                if (coreBudget > 1 && cost >= target) {
                    break;
                }
            }
            totalCost -= cost;
        }
        ends[core] = cursor;
    }
    output[TASK_COUNT] = numTasks;
    output[CORE_COUNT] = input.cores;
    output[TILE_M] = BASE_M;
    output[TILE_N] = BASE_N;
    output[USED_CORES] = used;
    output[GROUP_SIZE] = input.groups;
    output[MAX_SELECTED_Q] = maxCount;
    output[MAGIC] = ABI_MAGIC;
    return true;
}
} // namespace arch92
} // namespace gsag
#endif
