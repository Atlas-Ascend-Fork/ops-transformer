/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_ROUTE_INDEX_H
#define MEGA_MOE_LAYERED_ROUTE_INDEX_H

#include "../mega_moe_send_mask.h"

namespace MegaMoeImpl {

// 单核按批生成有序索引时的 UB 视图，索引发送及后续计算只使用 GM 结果。
struct LayeredRouteIndexScratch {
    uint32_t batchRoutes;
    __ubuf__ uint8_t* indicesUb;
    __ubuf__ uint8_t* selectedUb;
    __ubuf__ int32_t* countsUb;

    __aicore__ inline LayeredRouteIndexScratch(uint64_t totalRoutes, uint32_t expertCount, uint32_t availableBytes,
                                               uint32_t indexBytes, uint32_t compareBytesPerGroup)
    {
        const uint32_t countBytes =
            Ops::Base::CeilAlign(expertCount * static_cast<uint32_t>(ALIGN_32), static_cast<uint32_t>(ALIGN_256));
        const uint32_t groupBytes =
            ALIGN_256 * (sizeof(int32_t) + (1U + DOUBLE_BUFFER) * indexBytes) + compareBytesPerGroup;
        const uint32_t maxRoutes = (availableBytes - ALIGN_512 - countBytes) / groupBytes * ALIGN_256;
        const uint32_t alignedRoutes = static_cast<uint32_t>(Ops::Base::CeilAlign(totalRoutes, uint64_t(ALIGN_256)));
        batchRoutes = alignedRoutes < maxRoutes ? alignedRoutes : maxRoutes;
        const uint32_t batchBytes = batchRoutes * indexBytes;
        indicesUb = reinterpret_cast<__ubuf__ uint8_t*>(ALIGN_512 + batchRoutes * sizeof(int32_t));
        selectedUb = indicesUb + batchBytes + batchRoutes / ALIGN_256 * compareBytesPerGroup;
        countsUb = reinterpret_cast<__ubuf__ int32_t*>(selectedUb + DOUBLE_BUFFER * batchBytes);
    }
};

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline GM_ADDR MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GetSendRouteIndexSlot(uint32_t expertId) const
{
    const uint32_t targetRank = expertId / moeExpertPerRank_;
    const uint32_t localExpert = expertId % moeExpertPerRank_;
    if (targetRank == rankId_) {
        // 本卡专家直接构建接收槽，省去本卡复制。
        return params_.communication.layout.maskRecv.get_ptr(params_.communication.base) +
               (static_cast<uint64_t>(localExpert) * worldSize_ + rankId_) * routeIndexSlotBytes_;
    }
    return params_.workspace.layout.urma.routeSend.get_ptr(params_.workspace.base) +
           static_cast<uint64_t>(expertId) * routeIndexSlotBytes_;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CopyExpertRouteIndexCounts(
    const WorkRange& expertRange, __ubuf__ int32_t* countsUb)
{
    const uint32_t expertEnd = expertRange.start + expertRange.count;
    const uint32_t localExpertBegin = rankId_ * moeExpertPerRank_;
    const uint32_t localExpertEnd = localExpertBegin + moeExpertPerRank_;
    uint32_t expertBegin = expertRange.start;
    // 发送暂存区按全局专家连续排列，仅进入、离开本卡专家范围时切换 GM 区域。
    while (expertBegin < expertEnd) {
        uint32_t copyEnd = expertEnd; // 默认搬完本核剩余 count。
        if (expertBegin < localExpertBegin && localExpertBegin < copyEnd) {
            copyEnd = localExpertBegin; // 搬到本卡专家区起点，下一段切换到接收区。
        } else if (expertBegin < localExpertEnd && localExpertEnd < copyEnd) {
            copyEnd = localExpertEnd; // 搬到本卡专家区终点，下一段切回发送暂存区。
        }
        const WorkRange copyRange{expertBegin, copyEnd - expertBegin};
        const uint64_t ubOffset = static_cast<uint64_t>(copyRange.start - expertRange.start) * ALIGN_32;
        auto* source = reinterpret_cast<__ubuf__ uint8_t*>(countsUb) + ubOffset;
        auto* destination = reinterpret_cast<__gm__ uint8_t*>(GetSendRouteIndexSlot(copyRange.start));
        const bool local = copyRange.start >= localExpertBegin && copyRange.start < localExpertEnd;
        const uint64_t gmPitch = routeIndexSlotBytes_ * (local ? worldSize_ : 1U);
        const CopyRows copyParams{static_cast<uint16_t>(copyRange.count), sizeof(int32_t), gmPitch, ALIGN_32};
        CopyUbToGm(destination, source, copyParams);
        expertBegin = copyEnd;
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ComputeExpertRouteIndices(
    const AivJobContext& job)
{
    const auto expertRange = GetBalancedWorkRange(worldSize_ * moeExpertPerRank_, job);
    if (expertRange.count == 0U) {
        return;
    }
    const uint64_t totalRoutes = static_cast<uint64_t>(m_) * topK_;
    const uint32_t availableBytes = COMM_WORK_UB_LIMIT - GetResetBatchElements() * sizeof(int32_t);
    const LayeredRouteIndexScratch scratch(totalRoutes, expertRange.count, availableBytes, routeIndexTypeBytes_,
                                           ROUTE_COMPARE_BYTES_PER_GROUP);
    auto* idsUb = reinterpret_cast<__ubuf__ int32_t*>(ALIGN_512);
    const uint32_t batchBytes = scratch.batchRoutes * routeIndexTypeBytes_;
    constexpr uint32_t COUNT_STRIDE = ALIGN_32 / sizeof(int32_t);
    LocalTensor<int32_t> counts(TPosition::VECCALC, reinterpret_cast<uint64_t>(scratch.countsUb),
                                expertRange.count * COUNT_STRIDE);
    Duplicate<int32_t>(counts, 0, expertRange.count * COUNT_STRIDE);
    PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>(); // Scalar 跨批累计各专家的 index 数量。
#if defined(MEGA_MOE_ARCH92_DEVICE)
    RouteIndexSelectorArch92 selector{routeIndexTypeBytes_, scratch.indicesUb + batchBytes,
                                      scratch.batchRoutes / BITS_PER_BYTE};
#else
    RouteIndexSelectorArch35 selector{routeIndexTypeBytes_};
#endif
    uint32_t outputSequence = 0U;
    for (uint64_t batchStart = 0U; batchStart < totalRoutes; batchStart += scratch.batchRoutes) {
        const uint64_t remaining = totalRoutes - batchStart;
        const uint32_t batchCount = remaining < scratch.batchRoutes ? remaining : scratch.batchRoutes;
        PipeFence<PIPE_V, PIPE_MTE2, SYNC_EVENT_ID1>(); // 旧批 IDs 和位置下标已被所有专家读取。
        CopyGmToUb(idsUb, reinterpret_cast<__gm__ int32_t*>(params_.expertIdxGmAddr) + batchStart,
                   batchCount * sizeof(int32_t));
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID1>();
        CreateTopkIndexBatch(routeIndexTypeBytes_, scratch.indicesUb, static_cast<int32_t>(batchStart), batchCount);
        for (uint32_t expertOffset = 0U; expertOffset < expertRange.count; ++expertOffset) {
            const uint32_t expertId = expertRange.start + expertOffset;
            const uint32_t bufferIdx = outputSequence++ % DOUBLE_BUFFER;
            auto* selected = scratch.selectedUb + bufferIdx * batchBytes;
            // 每次筛选与搬出均参与交接，零命中也配对；跨输入批次不重新初始化锁。
            asc_lock(PIPE_V, bufferIdx);
            selector.Select(idsUb, scratch.indicesUb, selected, expertId, batchCount);
            asc_unlock(PIPE_V, bufferIdx);
            PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
            const uint32_t matchedCount = static_cast<uint32_t>(selector.GetCount());
            const uint32_t previousCount = static_cast<uint32_t>(scratch.countsUb[expertOffset * COUNT_STRIDE]);
            const uint32_t capacity = params_.tilingData->compute.numMaxTokensPerRank;
            const uint32_t available = capacity - previousCount;
            const uint32_t copyCount = matchedCount < available ? matchedCount : available;
            auto* destination = GetSendRouteIndexSlot(expertId) + LAYERED_ROUTE_COUNT_HEADER_BYTES +
                                static_cast<uint64_t>(previousCount) * routeIndexTypeBytes_;
            scratch.countsUb[expertOffset * COUNT_STRIDE] = static_cast<int32_t>(previousCount + copyCount);
            asc_lock(PIPE_MTE3, bufferIdx);
            if (copyCount != 0U) {
                CopyUbToGm(destination, selected, copyCount * routeIndexTypeBytes_);
            }
            asc_unlock(PIPE_MTE3, bufferIdx);
        }
    }
    PipeFence<PIPE_S, PIPE_MTE3, SYNC_EVENT_ID3>(); // count 由 Scalar 更新，搬出各专家的最终槽头。
    CopyExpertRouteIndexCounts(expertRange, scratch.countsUb);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::SendExpertRouteIndices(const AivJobContext& job)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const auto& peermem = params_.communication.layout;
    for (uint32_t targetRank = job.jobIndex; targetRank < worldSize_; targetRank += job.totalJobs) {
        if (targetRank == rankId_) {
            continue;
        }
        Channel channel = comm_.GetChannel(targetRank);
        comm_.Lock(channel);
        auto batch = comm_.MakeBatchHandle(channel, GetRankWinAddrWithOffset(targetRank, 0));
        auto write = [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes) __attribute__((cce_aicore))
        {
            comm_.WriteNbiWithPeriodicCqe(targetRank, batch, dst, src, bytes);
        };
        uint32_t pendingWqes = 0U;
        for (uint32_t expert = 0U; expert < moeExpertPerRank_; ++expert) {
            GM_ADDR source = workspace.urma.routeSend.get_ptr(buffer) +
                             (static_cast<uint64_t>(targetRank) * moeExpertPerRank_ + expert) * routeIndexSlotBytes_;
            const uint32_t count = static_cast<uint32_t>(GmRead(reinterpret_cast<__gm__ int32_t*>(source)));
            const uint64_t dstOffset = peermem.maskRecv.offsetBytes +
                                       (static_cast<uint64_t>(expert) * worldSize_ + rankId_) * routeIndexSlotBytes_;
            // 空专家也发送槽头，覆盖上轮计数；调用方随后在同一通道发布就绪。
            const uint64_t bytes =
                LAYERED_ROUTE_COUNT_HEADER_BYTES + static_cast<uint64_t>(count) * routeIndexTypeBytes_;
            AppendBatchTransfer(comm_, batch, {GetRankWinAddrWithOffset(targetRank, dstOffset), source, bytes},
                                pendingWqes, write);
        }
        if (pendingWqes != 0U) {
            comm_.BatchCommit(batch);
        }
    }
}

// 按通信 wave 与源卡段的交集，直接分批读取有序 index。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReceiveDispatchFromSourceRank(
    uint32_t relayRank, uint32_t expertIdx, uint32_t srcServer, __gm__ uint8_t* expertIndexBase,
    const WorkRange& waveTokenRange, uint32_t& remoteBatchTokenCount)
{
    const uint32_t srcRank = srcServer * rankNumPerServer_ + relayRank % rankNumPerServer_;
    const uint32_t countIndex = expertIdx * worldSize_ + srcRank;
    const uint32_t rowStart = countIndex == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[countIndex - 1U]);
    const uint32_t rowEnd = static_cast<uint32_t>(cumsumInfoTensor_[countIndex]);
    const WorkRange sourceTokenRange{rowStart, rowEnd - rowStart};
    const WorkRange receiveTokenRange = IntersectWorkRanges(waveTokenRange, sourceTokenRange);
    if (receiveTokenRange.count == 0U) {
        return;
    }
    if (srcServer != serverId_) {
        EnsureDispatchSourceReady(relayRank, srcServer);
    }
    // 列表序号就是该源卡段内的目标行序号，直接定位 wave 交集，无需扫描之前的批次。
    auto* source =
        expertIndexBase + static_cast<uint64_t>(srcRank) * routeIndexSlotBytes_ + LAYERED_ROUTE_COUNT_HEADER_BYTES;
    auto* indicesUb = reinterpret_cast<__ubuf__ uint8_t*>(ALIGN_512);
    for (uint32_t processed = 0U; processed < receiveTokenRange.count;) {
        const uint32_t row = receiveTokenRange.start + processed;
        const uint32_t remaining = receiveTokenRange.count - processed;
        const uint32_t count =
            remaining < DISPATCH_RECEIVE_BATCH_TOKEN_CAPACITY ? remaining : DISPATCH_RECEIVE_BATCH_TOKEN_CAPACITY;
        // indices 只由 Scalar 构造 metadata 时读取，下一批覆盖前等待其读取结束。
        PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID4>();
        CopyGmToUb(indicesUb, source + static_cast<uint64_t>(row - rowStart) * routeIndexTypeBytes_,
                   count * routeIndexTypeBytes_);
        PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>();
        auto receive = [&](auto* indices) __attribute__((cce_aicore))
        {
            if (relayRank == rankId_) {
                CopyLocalDispatchRound(expertIdx, srcRank, row, count, indices);
            } else {
                AppendRemoteDispatchRound(relayRank, expertIdx, srcServer, srcRank, row, count, remoteBatchTokenCount,
                                          indices);
            }
        };
        if (routeIndexTypeBytes_ == sizeof(int16_t)) {
            receive(reinterpret_cast<__ubuf__ int16_t*>(indicesUb));
        } else {
            receive(reinterpret_cast<__ubuf__ int32_t*>(indicesUb));
        }
        processed += count;
    }
}

/*
 * 接收指定来源 Server 的数据，依次遍历本核负责的 relay 和当前 wave 覆盖的专家。
 * 每个 relay 的尾批在切换 relay 前完成，不跨来源 Server 保留 metadata。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReceiveDispatchFromServer(
    uint32_t srcServer, const WorkRange& expertRange, const WorkRange& waveTokenRange)
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    for (uint32_t srcRankInServer = 0U; srcRankInServer < rankNumPerServer_; ++srcRankInServer) {
        const uint32_t relayRank = serverId_ * rankNumPerServer_ + srcRankInServer;
        if (relayRank >= worldSize_ || !IsChannelOwner(relayRank)) {
            continue;
        }
        uint32_t remoteBatchTokenCount = 0U;
        for (uint32_t expertOffset = 0U; expertOffset < expertRange.count; ++expertOffset) {
            const uint32_t expertIdx = expertRange.start + expertOffset;
            auto* expertIndexBase =
                reinterpret_cast<__gm__ uint8_t*>(peermem.maskRecv.get_ptr(commBuffer) +
                                                  static_cast<uint64_t>(expertIdx) * worldSize_ * routeIndexSlotBytes_);
            ReceiveDispatchFromSourceRank(relayRank, expertIdx, srcServer, expertIndexBase, waveTokenRange,
                                          remoteBatchTokenCount);
        }
        if (relayRank != rankId_ && remoteBatchTokenCount != 0U) {
            ReceiveRemoteDispatchBatch(relayRank, srcServer, remoteBatchTokenCount);
        }
    }
}

// 本 Server 来源通常先就绪，优先完成其二级接收，再等待跨 Server 一级传输的数据。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReceiveDispatchFromServers(
    const WorkRange& expertRange, const WorkRange& waveTokenRange)
{
    ReceiveDispatchFromServer(serverId_, expertRange, waveTokenRange);
    for (uint32_t srcServer = 0U; srcServer < serverNum_; ++srcServer) {
        if (srcServer == serverId_) {
            continue;
        }
        ReceiveDispatchFromServer(srcServer, expertRange, waveTokenRange);
    }
}

/*
 * 当前通信 wave 与各源卡行段分别求交。本地中继直接搬入，远端中继攒批读取。
 * 每完成一组 256 行，发布一次 GMM1 Dispatch 就绪通知。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReceiveDispatchTokenRange(
    const ExpertTokenRange& range)
{
    const uint32_t expertBegin = range.begin.expertIdx;
    const uint32_t expertEnd = range.end.expertIdx + (range.end.tokenIndexInExpert != 0U ? 1U : 0U);
    if (expertBegin >= expertEnd || expertBegin >= moeExpertPerRank_) {
        return;
    }
    PrepareDispatchReceive();
    // wave 端点是专家内偏移，统一换算成全局紧凑行；末端也支持 expertIdx == 专家数。
    const uint32_t beginRow =
        (expertBegin == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[expertBegin * worldSize_ - 1U])) +
        range.begin.tokenIndexInExpert;
    uint32_t endRow =
        (range.end.expertIdx == 0U ? 0U :
                                     static_cast<uint32_t>(cumsumInfoTensor_[range.end.expertIdx * worldSize_ - 1U])) +
        range.end.tokenIndexInExpert;
    endRow = endRow < maxOutputSize_ ? endRow : maxOutputSize_;
    const WorkRange waveTokenRange{beginRow, endRow > beginRow ? endRow - beginRow : 0U};
    if (waveTokenRange.count == 0U) {
        return;
    }
    const WorkRange expertRange{expertBegin, expertEnd - expertBegin};
    ReceiveDispatchFromServers(expertRange, waveTokenRange);
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_LAYERED_ROUTE_INDEX_H
