/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSAG_DETERMINISTIC_DQ_H
#define GBSAG_DETERMINISTIC_DQ_H

#include <type_traits>
#include "kernel_operator.h"

namespace GBSAG {

// Private intervals follow (batch, KV head, micro-tile). Only a group
// crossing a core boundary needs another FP32 partial. TND uses the actual
// batch length and restores token-major order when writing the final output.
struct DeterministicDqPlan {
    static constexpr uint32_t MAX_CORES = 64;
    uint64_t begin[MAX_CORES];
    uint64_t end[MAX_CORES];
    uint64_t base[MAX_CORES];
    uint64_t elements = 0;
    uint32_t cores = 0;
    uint32_t batch = 0;
    uint32_t head = 0;
    uint32_t kvStart = 0;
    uint32_t length = 0;

    __aicore__ inline void Init(const __gm__ GenericBlockSparseAttentionGradTilingData* t, GM_ADDR metadata,
                                GM_ADDR cuSeqQ, GM_ADDR cuSeqKv, uint32_t core, GM_ADDR sparseCount)
    {
        const auto* meta = reinterpret_cast<const __gm__ int32_t*>(metadata);
        const auto* q = reinterpret_cast<const __gm__ int64_t*>(cuSeqQ);
        const auto* kv = reinterpret_cast<const __gm__ int64_t*>(cuSeqKv);
        cores = static_cast<uint32_t>(meta[4]);
        uint32_t cuts[MAX_CORES + 1];
        const bool balanced = cores > 1 && t->inputLayout == 0 && t->kvHeads == 1 &&
                              static_cast<uint32_t>(meta[0]) > cores &&
                              BuildCuts(t, meta, q, kv, reinterpret_cast<const __gm__ int32_t*>(sparseCount), cuts);
        InitCuts(t, meta, q, kv, core, balanced ? cuts : nullptr);
        SetOffsets(t->dqSize);
        if (balanced && elements > t->dQOutSize / sizeof(float)) {
            InitCuts(t, meta, q, kv, core, nullptr);
            SetOffsets(t->dqSize);
        }
    }

private:
    __aicore__ inline void SetOffsets(uint64_t dqSize)
    {
        end[cores - 1] = dqSize;
        elements = 0;
        for (uint32_t c = 0; c < cores; ++c) {
            base[c] = elements;
            elements += end[c] - begin[c];
        }
    }

    // Fixed prefix cuts over packet costs; no dynamic task stealing or Metadata writes.
    __aicore__ inline bool BuildCuts(const __gm__ GenericBlockSparseAttentionGradTilingData* t,
                                     const __gm__ int32_t* meta, const __gm__ int64_t* q, const __gm__ int64_t* kv,
                                     const __gm__ int32_t* counts, uint32_t* cuts)
    {
        constexpr uint32_t packetRows = 128;
        const uint32_t tileRows = t->numHeads < packetRows ? t->numHeads : packetRows;
        const uint32_t perPacket = packetRows / tileRows;
        const uint32_t chunks = (t->numHeads + packetRows - 1) / packetRows;
        const uint32_t columns = (t->maxKvSeqlen + t->blockShapeY - 1) / t->blockShapeY;
        const uint32_t tasks = static_cast<uint32_t>(meta[0]);
        uint64_t total = 0;
        uint64_t oldPeak = 0;
        uint64_t newPeak = 0;
        uint64_t maxTask = 0;
        cuts[0] = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            uint64_t prefix = 0;
            uint64_t part = 0;
            uint32_t task = 0;
            uint32_t nextCut = 1;
            for (uint32_t b = 0; b < t->batch; ++b) {
                const uint32_t qRows = static_cast<uint32_t>(q[b + 1] - q[b]);
                const uint32_t kRows = static_cast<uint32_t>(kv[b + 1] - kv[b]);
                for (uint32_t k = 0; k < kRows; k += t->blockShapeY) {
                    const int32_t value = counts[static_cast<uint64_t>(b) * columns + k / t->blockShapeY];
                    const uint32_t count =
                        value < 0 ? 0 : (static_cast<uint32_t>(value) < qRows ? static_cast<uint32_t>(value) : qRows);
                    const uint64_t cost = (static_cast<uint64_t>(count) * chunks + perPacket - 1) / perPacket;
                    const uint32_t rows = kRows - k < t->blockShapeY ? kRows - k : t->blockShapeY;
                    for (uint32_t off = 0; off < rows; off += t->basicKVBlockSize) {
                        ++task;
                        prefix += cost;
                        part += cost;
                        if (pass == 0) {
                            maxTask = maxTask > cost ? maxTask : cost;
                            const uint32_t tail = static_cast<uint32_t>(meta[2]);
                            const uint32_t boundary =
                                nextCut * static_cast<uint32_t>(meta[1]) + (nextCut < tail ? nextCut : tail);
                            if (task == boundary) {
                                oldPeak = oldPeak > part ? oldPeak : part;
                                part = 0;
                                ++nextCut;
                            }
                        } else if (nextCut < cores &&
                                   (prefix * cores >= total * nextCut || task == tasks - (cores - nextCut))) {
                            cuts[nextCut++] = task;
                            newPeak = newPeak > part ? newPeak : part;
                            part = 0;
                        }
                    }
                }
            }
            if (task != tasks) {
                return false;
            }
            if (pass == 0) {
                total = prefix;
                if (total == 0) {
                    return false;
                }
            } else {
                newPeak = newPeak > part ? newPeak : part;
            }
        }
        cuts[cores] = tasks;
        return newPeak + maxTask <= oldPeak;
    }

    __aicore__ inline void InitCuts(const __gm__ GenericBlockSparseAttentionGradTilingData* t,
                                    const __gm__ int32_t* meta, const __gm__ int64_t* q, const __gm__ int64_t* kv,
                                    uint32_t core, const uint32_t* cuts)
    {
        const bool packed = t->inputLayout != 0;
        const uint32_t tile = t->basicKVBlockSize;
        const uint32_t y = t->blockShapeY;
        const uint32_t perBlock = (y + tile - 1) / tile;
        const uint64_t row = static_cast<uint64_t>(t->numHeads) * t->headDim;
        // Walk the batch prefixes once for all cuts, skipping empty KV batches.
        uint32_t first = 0;
        uint32_t perHead = 0;
        uint32_t nextBatch = 0;
        uint32_t start = 0;
        for (uint32_t c = 0; c < cores; ++c) {
            while (start - first >= perHead * t->kvHeads) {
                first += perHead * t->kvHeads;
                const uint32_t n = packed ? t->maxKvSeqlen : kv[nextBatch + 1] - kv[nextBatch];
                ++nextBatch;
                perHead = n / y * perBlock + (n % y + tile - 1) / tile;
            }
            const uint32_t b = nextBatch - 1;
            const uint32_t h = (start - first) / perHead;
            const uint32_t k = (start - first) % perHead;
            const uint64_t firstQ = packed ? static_cast<uint64_t>(b) * t->maxQSeqlen : q[b];
            const uint64_t rows = packed ? t->maxQSeqlen : q[b + 1] - q[b];
            const uint64_t group = rows * row / t->kvHeads;
            begin[c] = firstQ * row + h * group;
            if (c != 0) {
                end[c - 1] = begin[c] + (k != 0 ? group : 0);
            }
            const uint32_t tail = static_cast<uint32_t>(meta[2]);
            const uint32_t next = cuts != nullptr ?
                                      cuts[c + 1] :
                                      (c + 1) * static_cast<uint32_t>(meta[1]) + (c + 1 < tail ? c + 1 : tail);
            if (c == core) {
                batch = b;
                head = h;
                kvStart = k / perBlock * y + k % perBlock * tile;
                length = next - start;
            }
            start = next;
        }
    }
};

// Ordinary kernels need no per-core interval arrays.
struct EmptyDqPlan {};

template <bool Deterministic>
using DqPlan = std::conditional_t<Deterministic, DeterministicDqPlan, EmptyDqPlan>;

} // namespace GBSAG

#endif
