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
 * \file mega_moe_tiling_a2a3.h
 * \brief
 */

#ifndef ASCENDC_MEGA_MOE_TILING_H
#define ASCENDC_MEGA_MOE_TILING_H

#include "moe_permute_prologue/moe_permute_prologue_tiling.h"
#include <cstdint>
#ifndef __CCE__
#include <cstdlib>
#endif

#ifdef __CCE__
#define MEGA_MOE_POLICY_HOST_DEVICE __forceinline__[host, aicore]
#else
#define MEGA_MOE_POLICY_HOST_DEVICE
#endif

namespace MegaMoeConfig {
constexpr int64_t DEFAULT_PERMUTE_CHUNK_TOKENS = 2048;
// A3 普通路径在通信域只够旧版 1K 窗口时回退的最小 chunk；2K 能装下时仍优先 2K。
constexpr int64_t A3_SMALL_PERMUTE_CHUNK_TOKENS = 1024;
constexpr int64_t A2_DEFAULT_PERMUTE_CHUNK_TOKENS = 1024;
constexpr int64_t BATCHED_PERMUTE_CHUNK_TOKENS = 8192;
constexpr uint64_t A3_SINGLE_HISTOGRAM_MAX_RECV_ROWS = 4096;
constexpr uint32_t A3_BF16_INTERMEDIATE_FACTOR = 3; // GMM1 输出占 2I 列，激活结果占 I 列。

// 接收预算较小时，BF16/W4A8 逐批复用一份专家计数表，减少 workspace 开销。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool UseSingleA3Histogram(uint64_t recvRoundBudget, bool isW8A8)
{
    return !isW8A8 && recvRoundBudget <= A3_SINGLE_HISTOGRAM_MAX_RECV_ROWS;
}

constexpr int64_t A3_COMM_CHUNK = 2048;

// 普通 W4A8 的 D 区紧跟逐 token Scale。最小通信窗口可能没有填充空间，保留原偏移。
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t A3W4A8CombineOffset(int64_t scaleEnd, int64_t outputBytes,
                                                                  int64_t windowTail)
{
    constexpr int64_t alignment = 512; // A3 GM 写回对齐字节数。
    const int64_t aligned = (scaleEnd + alignment - 1) / alignment * alignment;
    return aligned <= windowTail - outputBytes ? aligned : scaleEnd;
}

// GMM2 复用 H 列的输入区，GMM1 输出和激活结果另占 3I 列。
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool CompactBf16Rows(uint64_t hidden, uint64_t intermediate)
{
    return intermediate > 0 && hidden > A3_BF16_INTERMEDIATE_FACTOR * intermediate;
}

// 完整通信批按单批最大轮数预留，尾批按实际 token 数对应的最坏接收行数计算。
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint64_t A3RoundTableSlots(uint64_t bs, uint64_t maxRecvRowsPerToken,
                                                                 uint64_t recvRoundBudget, uint64_t maxRoundsPerBatch,
                                                                 uint64_t commChunk = A3_COMM_CHUNK)
{
    const uint64_t fullBatches = bs / commChunk;
    const uint64_t tailTokens = bs % commChunk;
    return fullBatches * maxRoundsPerBatch + (tailTokens * maxRecvRowsPerToken + recvRoundBudget - 1) / recvRoundBudget;
}

enum class Platform : uint32_t {
    A2,
    A3
};

// Limits of the Atlas A2 winOut routing layout, shared by the host tiling, the torch extension and the kernels.
// The host and kernel copies of these values are tied to them by static_assert.
constexpr int64_t A2_MAX_EXPERTS_PER_RANK = 128;     // largest expertPerRank the fixed TPE and flag layout covers
constexpr int64_t A2_TPE_ALIGN = 128;                // alignment, in int32, of one TPE row (epSize * expertPerRank + 1)
constexpr int64_t A2_ALLGATHER_FLAG_SLOT_BYTES = 64; // one cache line per allgather flag slot (16 int32)

// Cross-server allgather staging inside the Atlas A2 winOut TPE reserve, with offsets relative to the start of
// that reserve. The staging shares the reserve with the TPE rows instead of extending it: it begins right after
// the rows that ResetTokenPerExpert clears, so the reserve has to hold the larger of the two, not their sum.
struct A2AllGatherStagingLayout {
    int64_t usedBytes;         // TPE rows in use: epSize * paddedExpertNumAligned int32
    int64_t dataStagingOffset; // epSize RDMA source blocks of paddedExpertNumAligned int32
    int64_t flagStagingOffset; // epSize flag slots of A2_ALLGATHER_FLAG_SLOT_BYTES
    int64_t stagingEnd;        // end of the staging
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr A2AllGatherStagingLayout MakeA2AllGatherStagingLayout(
    int64_t epSize, int64_t paddedExpertNumAligned)
{
    const int64_t int32Bytes = static_cast<int64_t>(sizeof(int32_t));
    const int64_t usedBytes = epSize * paddedExpertNumAligned * int32Bytes;
    return A2AllGatherStagingLayout{usedBytes, usedBytes, 2 * usedBytes,
                                    2 * usedBytes + epSize * A2_ALLGATHER_FLAG_SLOT_BYTES};
}

// Bytes reserved at the back of the Atlas A2 winOut for TPE together with the allgather staging that shares it.
// TPE alone is sized for A2_MAX_EXPERTS_PER_RANK experts per rank; the staging grows with the experts in use.
// The host ccl_buffer_size check and the kernel offsets both take this value. Every term is computed in int64
// and stays below 2^25 for the largest configuration the tiling admits (epSize 128, expertPerRank 128).
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t A2TokenPerExpertReservedBytes(int64_t epSize, int64_t expertPerRank)
{
    const int64_t maxPadded = (epSize * A2_MAX_EXPERTS_PER_RANK + 1 + A2_TPE_ALIGN - 1) / A2_TPE_ALIGN * A2_TPE_ALIGN;
    const int64_t usedPadded = (epSize * expertPerRank + 1 + A2_TPE_ALIGN - 1) / A2_TPE_ALIGN * A2_TPE_ALIGN;
    const int64_t baseBytes = epSize * maxPadded * static_cast<int64_t>(sizeof(int32_t));
    const int64_t stagingEnd = MakeA2AllGatherStagingLayout(epSize, usedPadded).stagingEnd;
    return baseBytes > stagingEnd ? baseBytes : stagingEnd;
}

// Route-table caches that the Atlas A2 kernels keep at the top of UB. They grow downwards from the end of UB in
// this order: TPE send view, TPE receive view, preSum for dispatch, preSum for combine and, with the batched
// dispatch, the batch send bases and the batch receive bases. Both A2 kernels build their tensors from it.
struct A2RouteCacheUbLayout {
    int64_t routeCacheNum;        // entries of one flat route table: epSize * expertPerRank
    int64_t expertPerRankAligned; // expertPerRank padded to 32 bytes
    int64_t routeCacheBytes;      // bytes of one flat route table, padded to 32 bytes
    int64_t tpeCacheBytes;        // bytes of the padded [epSize][expertPerRankAligned] receive layout
    int64_t batchSendBytes;       // bytes of the batch send bases, 0 without the batched dispatch
    int64_t batchRecvBytes;       // bytes of the batch receive bases, 0 without the batched dispatch
    int64_t totalBytes;           // bytes the caches occupy at the top of UB
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr A2RouteCacheUbLayout MakeA2RouteCacheUbLayout(int64_t epSize,
                                                                                    int64_t expertPerRank,
                                                                                    bool batchedDispatch)
{
    constexpr int64_t alignBytes = 32; // one UB block
    const int64_t int32Bytes = static_cast<int64_t>(sizeof(int32_t));
    const int64_t routeCacheNum = epSize * expertPerRank;
    const int64_t routeCacheNumBytes = routeCacheNum * int32Bytes;
    const int64_t routeCacheBytes = (routeCacheNumBytes + alignBytes - 1) / alignBytes * alignBytes;
    // The receive bases are indexed [peer][group] with the padded expert count, so the padding of every peer
    // row lies inside their region.
    const int64_t alignedNumBytes = (expertPerRank * int32Bytes + alignBytes - 1) / alignBytes * alignBytes;
    const int64_t expertPerRankAligned = alignedNumBytes / int32Bytes;
    const int64_t tpeCacheNumBytes = epSize * expertPerRankAligned * int32Bytes;
    const int64_t tpeCacheBytes = (tpeCacheNumBytes + alignBytes - 1) / alignBytes * alignBytes;
    const int64_t batchSendBytes = batchedDispatch ? routeCacheBytes : 0;
    const int64_t batchRecvBytes = batchedDispatch ? tpeCacheBytes : 0;
    return A2RouteCacheUbLayout{routeCacheNum,
                                expertPerRankAligned,
                                routeCacheBytes,
                                tpeCacheBytes,
                                batchSendBytes,
                                batchRecvBytes,
                                3 * routeCacheBytes + tpeCacheBytes + batchSendBytes + batchRecvBytes};
}

// One entry of the batched-dispatch allowlist: the MoE shape it admits and the EP sizes it was verified with.
// The admitted EP sizes of an entry are the powers of two from minEpSize to maxEpSize. firstProjectionWidth is
// the gate/up output width (2 * intermediate size). The gate does not look at the weight dtype.
struct BatchedDispatchShape {
    int64_t hiddenSize;
    int64_t firstProjectionWidth;
    int64_t expertCount;
    int64_t topK;
    int64_t minEpSize;
    int64_t maxEpSize;
};

// Admission to the batched dispatch is an allowlist: platform, hidden, gate/up width, expert count, topK and EP
// size must all equal one entry of the tables below. Each entry was verified for its UB budget, its winOut
// window size and its cross-server behaviour, and those depend on the whole combination, so a new model shape is
// added to a table together with a tiling test rather than derived from a range. A shape that differs in any
// field keeps the legacy dispatch; the batched-dispatch tests of the host tiling list such shapes.
// Shapes admitted on Atlas A2 and Atlas A3 alike, sorted by hidden, gate/up width, expert count, topK and EP size.
constexpr BatchedDispatchShape kA2A3BatchedDispatchShapes[] = {
    {2048, 1024, 256, 8, 2, 8},  // EP2, EP4 and EP8
    {2560, 1280, 512, 10, 8, 8}, // EP8 on both platforms; EP16 is admitted on Atlas A3 only
};
// Shapes admitted on Atlas A2 only, sorted by hidden, gate/up width, expert count, topK and EP size.
constexpr BatchedDispatchShape kA2BatchedDispatchShapes[] = {
    // One server (EP8) or two servers of eight ranks (EP16), also when a model mixes W4A8 and W8A8 weights
    // between its layers. With W4A8 weights the shape relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) to
    // fit the sender-side preprocess into 192 KB UB.
    {4096, 2048, 512, 10, 8, 16},
    // One server; verified with W8A8 weights.
    {4096, 4096, 256, 6, 8, 8},
    // GLM-5.3-Flash: four servers of eight ranks (EP32).
    {4096, 4096, 288, 8, 32, 32},
    // DeepSeek-V4.1-Flash W4A8, one server. The sender-side MSD preprocess sizes its UB by hidden, so this shape
    // additionally relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) to fit 192 KB UB.
    {5120, 4608, 384, 6, 8, 8},
    // GLM-5.3: four servers of eight ranks (EP32). With W4A8 weights the sender-side MSD preprocess sizes its
    // UB by hidden, so this shape relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) to fit 192 KB UB.
    {6144, 4096, 256, 8, 32, 32},
    // One server (EP8) or two servers of eight ranks (EP16). With W4A8 weights the sender-side MSD preprocess
    // sizes its UB by hidden, so this shape relies on SelectMsdBatchRows (a2_a3_copy_helpers.hpp) as well.
    {6144, 6144, 128, 4, 8, 16},
};
// Shapes admitted on Atlas A3 only, in the same order.
constexpr BatchedDispatchShape kA3BatchedDispatchShapes[] = {
    {2560, 1280, 512, 10, 16, 16}, // two servers of eight ranks
    {4096, 2048, 512, 10, 8, 8},   // one server
};

// A shape matches an entry when hidden, gate/up width, expert count and topK are equal and the EP size is one of
// the powers of two of the entry's range.
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesBatchedDispatchShapes(const BatchedDispatchShape* shapes,
                                                                        int64_t count, int64_t hiddenSize,
                                                                        int64_t firstProjectionWidth,
                                                                        int64_t expertCount, int64_t topK,
                                                                        int64_t epSize)
{
    if (epSize <= 0 || (epSize & (epSize - 1)) != 0) {
        return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        const BatchedDispatchShape& shape = shapes[i];
        if (hiddenSize == shape.hiddenSize && firstProjectionWidth == shape.firstProjectionWidth &&
            expertCount == shape.expertCount && topK == shape.topK && epSize >= shape.minEpSize &&
            epSize <= shape.maxEpSize) {
            return true;
        }
    }
    return false;
}

#define MEGA_MOE_BATCHED_DISPATCH_ENTRY_COUNT(table) (sizeof(table) / sizeof(table[0]))

// The operator input checker validates BF16 input before either host or kernel uses this policy.
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool MatchesBatchedDispatchShape(Platform platform, int64_t hiddenSize,
                                                                       int64_t firstProjectionWidth,
                                                                       int64_t expertCount, int64_t topK,
                                                                       int64_t epSize)
{
    if (MatchesBatchedDispatchShapes(kA2A3BatchedDispatchShapes,
                                     MEGA_MOE_BATCHED_DISPATCH_ENTRY_COUNT(kA2A3BatchedDispatchShapes), hiddenSize,
                                     firstProjectionWidth, expertCount, topK, epSize)) {
        return true;
    }
    if (platform == Platform::A2) {
        return MatchesBatchedDispatchShapes(kA2BatchedDispatchShapes,
                                            MEGA_MOE_BATCHED_DISPATCH_ENTRY_COUNT(kA2BatchedDispatchShapes), hiddenSize,
                                            firstProjectionWidth, expertCount, topK, epSize);
    }
    if (platform == Platform::A3) {
        return MatchesBatchedDispatchShapes(kA3BatchedDispatchShapes,
                                            MEGA_MOE_BATCHED_DISPATCH_ENTRY_COUNT(kA3BatchedDispatchShapes), hiddenSize,
                                            firstProjectionWidth, expertCount, topK, epSize);
    }
    return false;
}

// Rollback switch of the Atlas A2 batched dispatch: MEGA_MOE_DISABLE_BATCHED_DISPATCH=1 keeps the
// legacy (non-batched) dispatch on the same build. It is read on every tiling call and only matters for
// the A2 shapes that the whitelist above admits to the batched dispatch.
#ifndef __CCE__
inline bool BatchedDispatchDisabledByEnv()
{
    const char* env = std::getenv("MEGA_MOE_DISABLE_BATCHED_DISPATCH");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}
#endif

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsBatchedDispatch(Platform platform, int64_t hiddenSize,
                                                                   int64_t firstProjectionWidth, int64_t expertCount,
                                                                   int64_t topK, int64_t epSize, bool bf16Output)
{
    return bf16Output &&
           MatchesBatchedDispatchShape(platform, hiddenSize, firstProjectionWidth, expertCount, topK, epSize);
}

// A2 permute chunk; keep this name and behavior for the torch extension's buffer-size query.
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetPermuteChunk(bool useBatchedDispatch)
{
    return useBatchedDispatch ? BATCHED_PERMUTE_CHUNK_TOKENS : A2_DEFAULT_PERMUTE_CHUNK_TOKENS;
}

// A3 permute chunk: normal dispatch prefers the 2K default (host may fall back to 1K).
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetA3PermuteChunk(bool useBatchedDispatch)
{
    return useBatchedDispatch ? BATCHED_PERMUTE_CHUNK_TOKENS : DEFAULT_PERMUTE_CHUNK_TOKENS;
}

// Task ownership of the Atlas A2 batched-dispatch sender. One batch sends `groups` expert groups to
// every rank of the EP group; a cell (destination rank, expert group) is sent by one or more vector
// cores, which split its rows.
constexpr uint32_t A2_RANKS_PER_SERVER = 8U;

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool IsCrossServerRank(uint32_t rank, int32_t serverId)
{
    return static_cast<int32_t>(rank / A2_RANKS_PER_SERVER) != serverId;
}

// A rank on another server is reached through RDMA. AIVRDMAPostSend (utils/hccl_shmem.hpp) reads the
// head of the destination queue, writes one request and publishes the next head without any mutual
// exclusion, so two cores posting to the same queue at the same time overwrite each other's request
// and the flag of the lost request never arrives. Every cross-server rank therefore has one owner among
// the vector cores, and that core sends all of the rank's groups itself. The legacy dispatch, the route
// table allgather and the combine let one core own each destination rank in the same way. Ranks on the
// local server are written directly and are spread over the cores by the task loop.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t CrossServerSendOwner(uint32_t rank, uint32_t coreNum)
{
    return rank % coreNum;
}

// Number of vector cores that split one cell of the local-server loop.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t DispatchWorkerCount(bool decodeFastPath, uint32_t coreNum,
                                                                   uint32_t tasks, uint32_t maxWorkers)
{
    if (decodeFastPath) {
        return 1U;
    }
    uint32_t workers = coreNum / tasks;
    if (workers > maxWorkers) {
        workers = maxWorkers;
    }
    return workers == 0U ? 1U : workers;
}

// Visits the cells that core `coreIdx` of `coreNum` sends for one batch of the Atlas A2 batched dispatch and
// calls `sendCell(task, crossServer)` once for each. A task is the cell (task % ep, task / ep): the
// destination rank and the expert group of the batch. First come the cells of the ranks on another server
// that the core owns (CrossServerSendOwner), one core sending every group of such a rank itself; then the
// share of the local-server cells, which the cores split with the task loop of the legacy dispatch: the
// tasks coreIdx / workers, coreIdx / workers + coreNum / workers, ... The cells of the other-server ranks
// are skipped in that loop, because their owner sent them already. Both loops step over the tasks once,
// so the work of a core grows linearly with the number of its cells. A cell whose rank has no rows is
// visited as well; the caller decides what to send.
template <class SendCell>
MEGA_MOE_POLICY_HOST_DEVICE void ForEachOwnedSendCell(uint32_t coreIdx, uint32_t coreNum, uint32_t workers,
                                                      uint32_t tasks, uint32_t ep, int32_t serverId,
                                                      SendCell&& sendCell)
{
    for (uint32_t rank = coreIdx; rank < ep; rank += coreNum) {
        if (!IsCrossServerRank(rank, serverId)) {
            continue;
        }
        for (uint32_t task = rank; task < tasks; task += ep) {
            sendCell(task, true);
        }
    }
    const uint32_t step = coreNum / workers;
    for (uint32_t task = coreIdx / workers; task < tasks; task += step) {
        if (!IsCrossServerRank(task % ep, serverId)) {
            sendCell(task, false);
        }
    }
}

// Rows of one cell that fall to worker `worker` of `workers`; `first` is the first of those rows. The
// slices of the workers cover [0, rows) without a gap or an overlap.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t SplitCellRows(uint32_t rows, uint32_t workers, uint32_t worker,
                                                             uint32_t& first)
{
    const uint32_t capacity = (rows + workers - 1U) / workers;
    first = worker * capacity;
    const uint32_t rest = rows > first ? rows - first : 0U;
    return rest < capacity ? rest : capacity;
}

// Row padding that the Atlas A2 batched dispatch keeps on every token row; the per-token scale rides in it.
// Both A2 kernels and the W4A8 preprocess take the padding of a dispatched row from this one constant.
constexpr uint32_t A2_BATCHED_ROW_PADDING = 32U;

// Row stride, in bytes, of the GMM1 input of the Atlas A2 W4A8 kernel. With the batched dispatch GMM1 reads its
// rows from the receive window. The rows that the senders preprocess and the rows that arrive from another
// server have to share that window: the latter are raw token rows (stride hiddenSize + A2_BATCHED_ROW_PADDING)
// that the receiver preprocesses in place, so the stride of a preprocessed row is the same. A GMM2 input row
// wider than hiddenSize keeps the stride that covers it; GMM1 then reads its rows from the workspace instead.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t W4A8Gmm1RowStride(uint32_t hiddenSize, uint32_t gmm2RowBytes,
                                                                 bool batchedDispatch)
{
    const uint32_t wide = hiddenSize > gmm2RowBytes ? hiddenSize : gmm2RowBytes;
    return batchedDispatch && wide == hiddenSize ? hiddenSize + A2_BATCHED_ROW_PADDING : wide;
}

// Largest batch in [0, 4] of the sender-MSD int8 -> int4 preprocess that fits ubBudgetBytes. One layout
// takes 10 * batchRows * hiddenSize + 64 * batchRows + 320 bytes. 0 means that not even one row fits; the
// caller then uses the row-wise preprocess.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint32_t SelectMsdBatchRows(uint32_t hiddenSize, uint32_t ubBudgetBytes)
{
    for (uint32_t rows = 4; rows > 0; --rows) {
        const uint64_t bytes = 10ULL * rows * hiddenSize + 64ULL * rows + 320ULL;
        if (bytes <= ubBudgetBytes) {
            return rows;
        }
    }
    return 0;
}
MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t GetA3CompactIndexMaxTokens(bool batched, int64_t topK)
{
    using namespace Mc2Tiling::MegaMoeCompactIndex;
    return batched ? BATCHED_MAX_TOKENS : MAX_ROUTE_ROWS / topK;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool SupportsA3CompactIndexShape(bool batched, int64_t tokens, int64_t experts,
                                                                       int64_t topK, int64_t ep)
{
    using namespace Mc2Tiling::MegaMoeCompactIndex;
    return ep > 0 && ep <= MAX_EP_WORLD_SIZE && experts > 0 &&
           experts <= (batched ? BATCHED_MAX_EXPERTS : COMPACT_MAX_EXPERTS) && topK > 0 &&
           topK <= (batched ? BATCHED_MAX_TOPK : MAX_TOPK) && tokens > 0 &&
           tokens <= GetA3CompactIndexMaxTokens(batched, topK);
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr bool A3CompactUsesInt16(int64_t maxTokens, int64_t topK)
{
    return maxTokens * topK <= 32768; // 32768：int16_t 可保存从 0 到 32767 的槽号。
}

struct A3CompactIndexWindowLayout {
    int64_t indexOffset; // Byte offset from A to the CompactIndex slots.
    int64_t aBytes;      // Token payload, CompactIndex slots and split-window local row indices.
    uint32_t chunkTokens;
    uint32_t indexStride; // Elements per (local expert, source rank).
    uint32_t indexBytes;  // Bytes per index element.
};

MEGA_MOE_POLICY_HOST_DEVICE constexpr int64_t CompactIndexExpandedRowBytes(int64_t tokens, int64_t topK)
{
    constexpr int64_t alignment = 512;
    const int64_t bytes = tokens * topK * sizeof(int32_t);
    return (bytes + alignment - 1) / alignment * alignment;
}

MEGA_MOE_POLICY_HOST_DEVICE constexpr A3CompactIndexWindowLayout GetA3CompactIndexWindowLayout(
    bool batched, int64_t maxTokens, int64_t experts, int64_t topK, int64_t hidden, int64_t permuteChunk)
{
    constexpr int64_t windowAlign = 512; // 512：通信窗口内各数据区的对齐粒度，单位为字节。
    constexpr int64_t indexAlign = 32;   // 32：索引槽按 UB 数据块的字节数向上对齐。
    const int64_t chunkTokens = maxTokens < permuteChunk ? maxTokens : permuteChunk;
    const int64_t indexBytes = A3CompactUsesInt16(maxTokens, topK) ? sizeof(int16_t) : sizeof(int32_t);
    // Only split windows keep chunk-local indices; ordinary windows retain the domain stride.
    const int64_t indexRows = batched ? chunkTokens : maxTokens;
    const int64_t indexStrideBytes = (indexRows * indexBytes + indexAlign - 1) / indexAlign * indexAlign;
    const int64_t tokenBytes =
        chunkTokens * (hidden + windowAlign); // 每行 int8 token 附带 512 B 行尾保留区，包含量化 scale。
    const int64_t indexOffset = (tokenBytes + windowAlign - 1) / windowAlign * windowAlign;
    const int64_t indexEnd = indexOffset + indexStrideBytes * experts;
    const int64_t aBytes = (indexEnd + windowAlign - 1) / windowAlign * windowAlign +
                           (batched ? CompactIndexExpandedRowBytes(chunkTokens, topK) : 0);
    return {indexOffset, aBytes, static_cast<uint32_t>(chunkTokens),
            static_cast<uint32_t>(indexStrideBytes / indexBytes), static_cast<uint32_t>(indexBytes)};
}

constexpr uint32_t SMALL_DISPATCH_EXPERTS = 16;
constexpr uint32_t DEFAULT_DISPATCH_EXPERTS = 8;
constexpr uint32_t FAST_PATH_MAX_BS = 64;
constexpr uint32_t SMALL_DISPATCH_MAX_BS = 1024;
constexpr uint32_t A2_DISPATCH_PEER_WORKERS = 4;

// EP × K 按每个 peer 各一行估算有效量化宽度，行尾的 512 B 只计入窗口布局。
// 16K / 64K 是单窗口调度的选形阈值，不代表硬件容量。W8A8 在 EP8 / EP16 下分别限 K ≤ 2048 / 1024。
// W4A8 在 AIV 上分行处理，允许更宽的输入，EP8 / EP16 下分别限 K ≤ 8192 / 4096。
constexpr uint32_t A3_DISPATCH_PROGRESS_MAX_EP = 16;
MEGA_MOE_POLICY_HOST_DEVICE constexpr bool UseA3SingleWindowProgress(uint32_t epSize, uint32_t hiddenSize,
                                                                     bool quantRouting, bool isW4A8, bool dedupOn)
{
    constexpr uint32_t peerWidthLimitW4 = 64 * 1024;
    constexpr uint32_t peerWidthLimitW8 = 16 * 1024;
    return !dedupOn && quantRouting && epSize > 0 && epSize <= A3_DISPATCH_PROGRESS_MAX_EP &&
           static_cast<uint64_t>(epSize) * hiddenSize <= (isW4A8 ? peerWidthLimitW4 : peerWidthLimitW8);
}

// Reserve a private, cache-line-isolated GM slot for each dispatch producer.
constexpr uint32_t DISPATCH_PROGRESS_STRIDE_BYTES = 512;

// For a small receive budget, reuse only the histogram rows beyond the active producers.
// The returned offset and the reserved region both preserve the progress cache-line stride.
MEGA_MOE_POLICY_HOST_DEVICE constexpr uint64_t A3W8ProgressHistogramOffset(uint64_t alignedExperts, uint32_t producers,
                                                                           uint32_t histogramRows, uint64_t recvRows)
{
    constexpr uint64_t smallReceiveBudgetRows = 128;
    if (producers == 0 || producers > histogramRows || recvRows > smallReceiveBudgetRows) {
        return 0;
    }
    constexpr uint64_t stride = DISPATCH_PROGRESS_STRIDE_BYTES;
    const uint64_t rowBytes = alignedExperts * sizeof(int32_t);
    const auto begin = (producers * rowBytes + stride - 1) / stride * stride;
    return begin + producers * stride <= histogramRows * rowBytes ? begin : 0;
}
} // namespace MegaMoeConfig

#undef MEGA_MOE_POLICY_HOST_DEVICE

#define MEGA_MOE_QUANT_MODE_NO_QUANT 0
#define MEGA_MOE_QUANT_MODE_PER_TOKEN 1

#define MEGA_MOE_QUANT_OUT_TYPE_UNDEFINED 0
#define MEGA_MOE_QUANT_OUT_TYPE_INT8 1
#define MEGA_MOE_QUANT_OUT_TYPE_INT4 2

#define SOC_ASCEND910B 0
#define SOC_ASCEND910_93 1

constexpr uint32_t MEGA_MOE_A3_MAX_SHARED_EXPERT_NUM = 2U;

struct MegaMoeA2A3TilingData {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t aivNum;
    uint32_t totalUbSize;
    uint32_t topK;
    uint32_t worldSize;
    uint32_t listLen;

    uint32_t moeExpertNum;
    uint32_t epWorldSize;
    uint32_t dispatchQuantMode;
    int64_t cclBufferSize;
    uint64_t maxRecvTokenNum;

    int32_t dispatchQuantOutDtype;
    uint32_t combineQuantMode;
    uint32_t commAlgCode;
    uint32_t numMaxTokensPerRank;
    uint32_t activationCode;
    float activationClamp;
    float activationParams1;
    float activationParams2;
    uint32_t isTransposeW1;
    uint32_t isTransposeW2;

    uint32_t hasBias1;
    uint32_t hasBias2;
    uint32_t hasXActiveMask;
    uint32_t hasScales;

    uint32_t isQuantRouting;
    uint32_t isW4A8;
    uint32_t sharedExpertNum;
    uint32_t sharedGmm2Bf16;
    uint32_t sharedIsQuant;
    uint32_t sharedIsW4A8;
    uint64_t sharedWorkspaceOffset;

    int32_t activationOutDtype;
    uint32_t weight1Interleave;

    // A3 接收侧 chunk（轮次切分）：
    // recvRoundBudget = 单轮接收预算 B（route 行，= min(maxRecvTokenNum, PERMUTE_CHUNK*EP*min(topK,epr))）
    // recvRoundsMax   = 轮表份数上限 = ceil(PERMUTE_CHUNK*EP*min(topK,epr) / B)，≥1
    // A2（发送侧 chunk）：recvRoundsMax = 1，B = maxRecvTokenNum（无接收侧轮次切分；
    //   单 chunk 接收行数 <= 总接收行数 <= maxRecvTokenNum，kernel 的 maxOutputSize 取 B）。
    uint64_t recvRoundBudget;
    uint64_t recvRoundsMax;

    // ===== 通信零冗余（Dedup）=====
    // host tiling 按算子属性 combine_comm_mode（=1 且单轮可行）置位。
    // dedupOn=0 时下列字段全 0、kernel 布局与基线逐位一致；=1 时偏移由
    // host mega_moe_dedup_layout 单一口径计算并经此透传（kernel 侧重算禁止）。
    uint32_t dedupOn;
    int64_t offsetExpandedDstToSrcRow; // peermem 打包区基址（rank 段 [slots|probs]）
    int64_t dedupOffsetD;              // Dedup D 区基址
    int64_t distTokenFirstPosSize;     // workspace FP 表段字节数
    int64_t distTokenLastPosSize;      // workspace LP 表段字节数
    int64_t dedupRowMetaSize;          // workspace rowMeta 段字节数
    // Independent shared intermediate width (2 * I_s).
    uint32_t sharedN;
    uint32_t useBatchedDispatch; // Final host-selected execution policy.
    // A3 sender chunk: normal dispatch selects 2048 or 1024; batched dispatch uses an 8192-token schedule.
    uint32_t permuteChunkTokens;
    MegaMoeConfig::A3CompactIndexWindowLayout compactIndexLayout;

    // The host derives the A3 pipeline schedule from the number of experts per rank.
    uint32_t gmm2Lag;      // Expert groups by which GMM2 trails GMM1 in the merged AIC loop.
    uint32_t combineLag;   // Target lag in expert groups between activation and Combine before the final drain.
    uint32_t actBatch;     // Expert groups per activation batch, with at most 15 batches per round.
    uint32_t combineBatch; // Maximum expert groups per Combine batch (1 to 8).
};

struct MegaMoeTilingDataQuant {
    MegaMoeA2A3TilingData common;
};

struct MegaMoeTilingDataNonQuant {
    MegaMoeA2A3TilingData common;
};
#endif
