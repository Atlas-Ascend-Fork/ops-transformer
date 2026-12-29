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
 * \file engram_fetch_utils.h
 * \brief engram_fetch算子公共头文件
 */

#ifndef ENGRAM_FETCH_UTILS_H
#define ENGRAM_FETCH_UTILS_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif

#include "../../common/moe/op_kernel/moe_engram_checks.h"
#include "../../common/moe/op_kernel/moe_engram_comm_context.h"
#include "../../common/moe/op_kernel/moe_engram_oom.h"
#include "../../common/moe/op_kernel/moe_engram_window.h"

namespace Mc2Kernel {
constexpr uint32_t HCCL_MAX_RANK_SIZE = 1024U;
constexpr uint32_t UB_ALIGN = EngramWindow::FETCH_UB_ALIGN;
constexpr uint32_t TILE_BYTES = EngramWindow::FETCH_TILE_BYTES;
constexpr uint32_t TILE_BYTES_INFER_MAX = 24U * 1024U;
constexpr uint32_t HCOMM_INIT_SIZE = EngramWindow::FETCH_HCOMM_BYTES;
constexpr uint32_t ENGRAM_BATCH_CAPACITY = 16U;
constexpr uint32_t ENGRAM_WQE_BYTES = ENGRAM_READ_WQEBBS * ENGRAM_WQEBB_BYTES;
constexpr uint32_t ENGRAM_BATCH_BUFFER_BYTES = ENGRAM_BATCH_CAPACITY * ENGRAM_WQE_BYTES;
constexpr int32_t BITS_PER_BYTE = 8;
constexpr uint32_t ALIGNED_LEN_256 = EngramWindow::FETCH_COMPARE_ALIGN;
constexpr uint32_t RELAY_BUFFER_NUM = EngramWindow::FETCH_RELAY_BUFFERS;
constexpr uint32_t RELAY_BUFFER_NUM_INFER = 6U;
using RelayQue = AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, RELAY_BUFFER_NUM_INFER>;

constexpr uint32_t STATE_OFFSET = 32U; // 状态、标志和计数槽的步长
static_assert(STATE_OFFSET == EngramWindow::COUNTER_BYTES, "Fetch counter accesses must match the window layout");
constexpr uint32_t NUM_SLOTS = EngramWindow::INDEX_SLOTS;
constexpr uint32_t UB_RESERVED_SIZE = EngramWindow::FETCH_UB_RESERVE;
constexpr uint32_t MAX_CHANNELS_PER_RANK = 3U;

// URMA WQE 配方：中间读 UNORDERED（cqe=0），每个提交序列收尾读带 fence CQE
// （SQ 内 WQE 有序执行，收尾 CQE 完成 = 整批完成）
#if __has_include("adv_api/hcomm/hcomm.h")
constexpr AscendC::UrmaWqeEntry URMA_UNORDERED_CFG = {
    .odr = 5,
    .fence = 1,
    .se = 0,
    .cqe = 0,
    .inlineEn = 0,
};

constexpr AscendC::UrmaWqeEntry URMA_CQE_CFG = {
    .odr = 6,
    .fence = 1,
    .se = 0,
    .cqe = 1,
    .inlineEn = 0,
};
#endif

struct CoreAssignment {
    uint32_t assignedRank;   // 本核负责的卡
    uint32_t idxInRankGroup; // 远端核=通道号；本地核=本地token分片序号
    uint32_t rankGroupSize;  // 远端核=该卡通道数；本地核=本地核总数
};

struct TokenRangeAssignment {
    uint32_t start;
    uint32_t count;
};

struct OwnerAssignment {
    uint32_t ownerCnt{0U};
    uint32_t totalTokens{0U};
    uint32_t assignedCnt{0U};
    uint32_t coreIdxInOwner{0U};
    uint32_t coreCntOfOwner{1U};
};

__aicore__ inline TokenRangeAssignment GetTokenRangeAssignment(uint32_t totalBlocks, uint32_t aivId, uint32_t numTokens)
{
    TokenRangeAssignment assignment{0U, 0U};
    if (totalBlocks == 0U) {
        return assignment;
    }
    uint32_t base = numTokens / totalBlocks;
    uint32_t remainder = numTokens % totalBlocks;
    assignment.start = aivId * base + ((aivId < remainder) ? aivId : remainder);
    assignment.count = base + ((aivId < remainder) ? 1U : 0U);
    return assignment;
}

__aicore__ inline CoreAssignment GetCoreAssignment(uint32_t totalBlocks, uint32_t aivId, uint32_t numRanks,
                                                   uint32_t rankId, uint32_t channelsPerRank)
{
    if (numRanks <= 1U) {
        return CoreAssignment{rankId, aivId, totalBlocks};
    }
    // 每张对端卡分到的通道数(=负责该卡的核数)，三者取小：
    // (totalBlocks-1)/(numRanks-1)：核预算，预留1核干本地拷贝后均摊
    // MAX_CHANNELS_PER_RANK：限制单卡通道上限
    // channelsPerRank：handle资源摊到每卡的实际通道数
    uint32_t maxChannel = (channelsPerRank < MAX_CHANNELS_PER_RANK) ? channelsPerRank : MAX_CHANNELS_PER_RANK;
    uint32_t usedChannelPerRank = (totalBlocks - 1U) / (numRanks - 1U);
    usedChannelPerRank = (usedChannelPerRank < maxChannel) ? usedChannelPerRank : maxChannel;
    uint32_t urmaCores = (numRanks - 1U) * usedChannelPerRank;
    if (aivId < urmaCores) {
        uint32_t rankIdx = aivId / usedChannelPerRank;
        uint32_t assignedRank = (rankIdx < rankId) ? rankIdx : (rankIdx + 1U); // 跳过本卡
        return CoreAssignment{assignedRank, aivId - rankIdx * usedChannelPerRank, usedChannelPerRank};
    }
    // 本地核：全部服务本卡，按(aivId-urmaCores)分片本地token
    return CoreAssignment{rankId, aivId - urmaCores, totalBlocks - urmaCores};
}

// 共享推理每核独占一条Jetty。Fetch和Wait按同一分核上限计算远端核范围，不从池大小推导每对端通道数。
__aicore__ inline CoreAssignment GetSharedInferCoreAssignment(uint32_t blocks, uint32_t core, uint32_t ranks,
                                                              uint32_t rank)
{
    constexpr uint32_t maxCoresPerPeer = MAX_CHANNELS_PER_RANK;
    return GetCoreAssignment(blocks, core, ranks, rank, maxCoresPerPeer);
}

__aicore__ inline __gm__ int32_t* GetDirectFetchBlockCountPtr(__gm__ const EngramCommContext* ctx)
{
    if ((ctx->channelsPerRank & ENGRAM_INFER_SHARED_JETTY_FLAG) == 0U) {
        return nullptr;
    }
    const uint64_t addr = ctx->hcommHandle[ENGRAM_FETCH_BLOCK_COUNT_SLOT];
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    RegisterEngramRange(addr, sizeof(int32_t));
#endif
    return reinterpret_cast<__gm__ int32_t*>(addr);
}

__aicore__ inline void PublishDirectFetchBlockCount(__gm__ const EngramCommContext* ctx, uint32_t blocks)
{
    auto* addr = GetDirectFetchBlockCountPtr(ctx);
    if (addr == nullptr) {
        return;
    }
    AscendC::GlobalTensor<int32_t> count;
    count.SetGlobalBuffer(addr, 1);
    count.SetValue(0, static_cast<int32_t>(blocks));
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        count);
}

template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

__aicore__ inline bool IsValidEntry(int32_t idx, int64_t totalEntries)
{
    return idx >= 0 && static_cast<int64_t>(idx) < totalEntries;
}

// GM -> UB(relay) -> GM 的分片拷贝, 单片长度不超过 tileBytes
__aicore__ inline void LocalCopySlice(RelayQue& relayQue, uint32_t tileBytes, GM_ADDR dst, GM_ADDR src, uint64_t len)
{
    AscendC::GlobalTensor<uint8_t> srcGm;
    AscendC::GlobalTensor<uint8_t> dstGm;
    srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
    dstGm.SetGlobalBuffer((__gm__ uint8_t*)dst);

    uint64_t off = 0;
    while (off < len) {
        uint64_t thisLen = (len - off > tileBytes) ? tileBytes : (len - off);
        AscendC::LocalTensor<uint8_t> tmp = relayQue.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams mte2Params{1U, static_cast<uint32_t>(thisLen), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint8_t> mte2Pad{false, 0, 0, 0};
        AscendC::DataCopyPad(tmp, srcGm[off], mte2Params, mte2Pad);
        relayQue.EnQue<uint8_t>(tmp);
        tmp = relayQue.DeQue<uint8_t>();
        AscendC::DataCopyParams mte3Params{1U, static_cast<uint16_t>(thisLen), 0U, 0U};
        AscendC::DataCopyPad(dstGm[off], tmp, mte3Params);
        relayQue.FreeTensor<uint8_t>(tmp);
        off += thisLen;
    }
}

// 按 ownerRank 用 mask 从 positions 中 gather 出该 rank 的 token 下标, 写入 tokenIdxInRank[runningOffset]
__aicore__ inline void GatherRankTokens(uint32_t ownerRank, uint32_t batchLen, uint32_t compareCntMax,
                                        uint32_t& runningOffset, const AscendC::LocalTensor<uint32_t>& rankCounts,
                                        const AscendC::LocalTensor<uint32_t>& rankOffsets,
                                        const AscendC::LocalTensor<uint32_t>& tokenIdxInRank,
                                        const AscendC::LocalTensor<int32_t>& rankIDs,
                                        const AscendC::LocalTensor<int32_t>& positions,
                                        const AscendC::LocalTensor<uint8_t>& mask)
{
    AscendC::CompareScalar(mask, rankIDs, static_cast<int32_t>(ownerRank), AscendC::CMPMODE::EQ, compareCntMax);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::LocalTensor<int32_t> dstRegion = tokenIdxInRank[runningOffset].ReinterpretCast<int32_t>();
    uint64_t rsvdCnt = 0;
    AscendC::GatherMask(dstRegion, positions, mask.ReinterpretCast<uint32_t>(), true, batchLen, {1, 1, 0, 0}, rsvdCnt);
    AscendC::PipeBarrier<PIPE_V>();
    SyncFunc<AscendC::HardEvent::V_S>();

    rankOffsets.SetValue(ownerRank, runningOffset);
    rankCounts.SetValue(ownerRank, static_cast<uint32_t>(rsvdCnt));
    runningOffset += static_cast<uint32_t>(rsvdCnt);
}

// SF 流水的一段: 从 sfTable 按 idxUb 的 globalIdx 逐行搬入 relay 并 EnQue(不等待)
__aicore__ inline void StageSfGroup(uint32_t groupIdx, uint32_t segTokenCnt, uint32_t rowsPerTile, uint32_t sfSlot,
                                    uint64_t sfBytes, int64_t totalEntries, GM_ADDR sfTableGM,
                                    const AscendC::LocalTensor<int32_t>& idxUb, RelayQue& relayQue)
{
    const uint32_t kStart = groupIdx * rowsPerTile;
    uint32_t count = segTokenCnt - kStart;
    if (count > rowsPerTile) {
        count = rowsPerTile;
    }
    AscendC::GlobalTensor<uint8_t> sfSrcGm;
    sfSrcGm.SetGlobalBuffer((__gm__ uint8_t*)sfTableGM);
    AscendC::DataCopyExtParams sfLoadParams{1U, static_cast<uint32_t>(sfBytes), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<uint8_t> sfPad{false, 0, 0, 0};
    AscendC::LocalTensor<uint8_t> batchBuf = relayQue.AllocTensor<uint8_t>();
    for (uint32_t k = 0; k < count; ++k) {
        int32_t globalIdx = idxUb.GetValue(kStart + k);
        if (!IsValidEntry(globalIdx, totalEntries)) {
            continue;
        }
        AscendC::DataCopyPad(batchBuf[static_cast<uint64_t>(k) * sfSlot],
                             sfSrcGm[static_cast<uint64_t>(globalIdx) * sfBytes], sfLoadParams, sfPad);
    }
    relayQue.EnQue<uint8_t>(batchBuf);
}

// 一个 batch 的 SF 搬运: 载入 indices, relayQue 深度做组间流水, 结果按 token 序落到 fetchedSf
__aicore__ inline void FetchSfBatch(uint32_t batchTokenBase, uint32_t curBatchLen, uint32_t rowsPerTile,
                                    uint32_t sfSlot, uint64_t sfBytes, int64_t totalEntries, GM_ADDR sfTableGM,
                                    const AscendC::LocalTensor<int32_t>& idxUb,
                                    AscendC::GlobalTensor<int32_t> indicesGm, AscendC::GlobalTensor<uint8_t> sfDstGm,
                                    const AscendC::DataCopyExtParams& sfStoreParams, RelayQue& relayQue)
{
    AscendC::DataCopyExtParams idxParams{1U, curBatchLen * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<int32_t> idxPad{false, 0, 0, 0};
    AscendC::DataCopyPad(idxUb, indicesGm[batchTokenBase], idxParams, idxPad);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    uint32_t totalGroups = (curBatchLen + rowsPerTile - 1U) / rowsPerTile;
    constexpr uint32_t pipeDepth = RELAY_BUFFER_NUM_INFER;
    uint32_t nextStage = 0U;
    const uint32_t prologue = (totalGroups < pipeDepth - 1U) ? totalGroups : (pipeDepth - 1U);
    for (uint32_t g = 0; g < prologue; ++g) {
        StageSfGroup(g, curBatchLen, rowsPerTile, sfSlot, sfBytes, totalEntries, sfTableGM, idxUb, relayQue);
        ++nextStage;
    }
    for (uint32_t g = 0; g < totalGroups; ++g) {
        if (nextStage < totalGroups) {
            StageSfGroup(nextStage, curBatchLen, rowsPerTile, sfSlot, sfBytes, totalEntries, sfTableGM, idxUb,
                         relayQue);
            ++nextStage;
        }
        AscendC::LocalTensor<uint8_t> batchBuf = relayQue.DeQue<uint8_t>();
        const uint32_t kStart = g * rowsPerTile;
        uint32_t count = curBatchLen - kStart;
        if (count > rowsPerTile) {
            count = rowsPerTile;
        }
        for (uint32_t k = 0; k < count; ++k) {
            int32_t globalIdx = idxUb.GetValue(kStart + k);
            if (!IsValidEntry(globalIdx, totalEntries)) {
                continue;
            }
            AscendC::DataCopyPad(sfDstGm[static_cast<uint64_t>(batchTokenBase + kStart + k) * sfBytes],
                                 batchBuf[static_cast<uint64_t>(k) * sfSlot], sfStoreParams);
        }
        relayQue.FreeTensor<uint8_t>(batchBuf);
    }
}

} // namespace Mc2Kernel

#endif
