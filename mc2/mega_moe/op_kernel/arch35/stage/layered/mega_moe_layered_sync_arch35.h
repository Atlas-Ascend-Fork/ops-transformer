/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_SYNC_ARCH35_H
#define MEGA_MOE_LAYERED_SYNC_ARCH35_H

namespace MegaMoeImpl {

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint32_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GetChannelOwnerBlock(uint32_t rank) const
{
    // 两级 Dispatch、Combine 和 Drain 共用逻辑 AIC 到通道的映射，由归属 block 的 AIV1 访问通道。
    return rank % blockNum_;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline bool MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::IsChannelOwner(uint32_t rank) const
{
    if constexpr (g_coreType == AIC) {
        return false;
    }
    return subBlockIdx_ == 1U && blockIdx_ == GetChannelOwnerBlock(rank);
}

template <TemplateMegaMoeLayeredTypeClass>
template <bool Unlock>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::DrainOwnedRemoteChannels()
{
    for (uint32_t peer = blockIdx_; peer < worldSize_; peer += blockNum_) {
        if (peer != rankId_) {
            auto channel = comm_.GetChannel(peer);
            auto batch = comm_.MakeBatchHandle(channel, GetRankWinAddrWithOffset(peer, 0));
            comm_.Drain(batch);
            if constexpr (Unlock) {
                comm_.Unlock(channel);
            }
        }
    }
}

/*
 * 通过同一个 owner 到同一对端的发送队列发布轮次。URMA/UBoE 用强保序尾写，
 * RoCE 按队列保序。consumed 通知在本卡所有读请求 Drain 后发出。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PublishOwnedEpoch(uint32_t fieldOffset)
{
    const uint64_t offset =
        params_.communication.layout.rankSync.offsetBytes + rankId_ * PEERMEM_SYNC_SLOT_SIZE + fieldOffset;
    GM_ADDR source = params_.communication.layout.syncCount.get_ptr(params_.communication.base) +
                     aivCoreIdx_ * PEERMEM_SYNC_SLOT_SIZE;
    for (uint32_t peer = blockIdx_; peer < worldSize_; peer += blockNum_) {
        if (peer == rankId_) {
            continue;
        }
        auto batch = comm_.MakeBatchHandle(comm_.GetChannel(peer), GetRankWinAddrWithOffset(peer, 0));
        comm_.WriteStrongNbiWithCqe(batch, GetRankWinAddrWithOffset(peer, offset), source, sizeof(uint32_t));
        comm_.BatchCommit(batch);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PublishRoutesAndSendDispatchTokens()
{
    if (IsChannelOwner(rankId_)) {
        // 建表时会检查本卡索引，就绪值由本卡 owner 直接发布。
        GM_ADDR localEpoch = params_.communication.layout.rankSync.get_ptr(params_.communication.base) +
                             rankId_ * PEERMEM_SYNC_SLOT_SIZE + LAYERED_ROUTE_INDEX_EPOCH_OFFSET;
        GmWrite(reinterpret_cast<__gm__ uint32_t*>(localEpoch), roundEpoch_);
        GmDataBarrier();
    }
    PublishOwnedEpoch(LAYERED_ROUTE_INDEX_EPOCH_OFFSET);
    for (uint32_t targetServer = 0U; targetServer < serverNum_; ++targetServer) {
        const uint32_t relayRank = targetServer * rankNumPerServer_ + rankIdInServer_;
        if (targetServer == serverId_ || relayRank >= worldSize_ || !IsChannelOwner(relayRank)) {
            continue;
        }
        auto batch = comm_.MakeBatchHandle(comm_.GetChannel(relayRank), GetRankWinAddrWithOffset(relayRank, 0));
        SubmitDispatchTransfers(batch, GetDispatchTokenTransfer(relayRank));
    }
}

template <bool FilterByGroup>
__aicore__ inline void PollPeerEpochs(__gm__ uint32_t* epochsGm, const CopyRows& rows, __ubuf__ uint32_t* epochs,
                                      __ubuf__ uint32_t* pending, __ubuf__ uint32_t* requiredGroups, uint32_t epoch)
{
    while (true) {
        CopyGmToUb(epochs, epochsGm, rows, GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
        if constexpr (FilterByGroup) {
            CheckCombineResultsReadyVF(epochs, requiredGroups, pending, rows.rows, epoch);
        } else {
            CheckLayeredEpochsVF(epochs, pending, rows.rows, epoch);
        }
        PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
        if (pending[0] == 0U) {
            return;
        }
        BackoffBeforeGmPollRetry();
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::WaitForRouteIndicesReady()
{
    const auto& commBuffer = params_.communication.base;
    auto* epochsGm = reinterpret_cast<__gm__ uint32_t*>(params_.communication.layout.rankSync.get_ptr(commBuffer) +
                                                        LAYERED_ROUTE_INDEX_EPOCH_OFFSET);
    // 复用建表前的 metadata 区；pending 使用尚未生成结果的专家计数区。
    auto* epochs = reinterpret_cast<__ubuf__ uint32_t*>(ubBufferUsedAddr_);
    auto* pending = reinterpret_cast<__ubuf__ uint32_t*>(expertTokenNumsOutTensor_);
    PollPeerEpochs<false>(
        epochsGm,
        CopyRows{static_cast<uint16_t>(worldSize_), sizeof(uint32_t), PEERMEM_SYNC_SLOT_SIZE, sizeof(uint32_t)}, epochs,
        pending, nullptr, roundEpoch_);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CollectSparseCombineDependencies(
    __ubuf__ uint32_t* requiredGroups, const WorkRange& tokenRange, uint32_t groupCount, uint32_t localGroup,
    uint32_t ranksPerGroup)
{
    auto* expertIds = reinterpret_cast<__ubuf__ int32_t*>(ALIGN_512);
    const uint64_t idCount = static_cast<uint64_t>(tokenRange.count) * topK_;
    auto* topkIdsGm =
        reinterpret_cast<__gm__ int32_t*>(params_.expertIdxGmAddr) + static_cast<uint64_t>(tokenRange.start) * topK_;
    for (uint64_t offset = 0U; offset < idCount; offset += TOPK_BATCH_ELEMENTS) {
        const uint64_t remaining = idCount - offset;
        const uint32_t batchCount = remaining < TOPK_BATCH_ELEMENTS ? remaining : TOPK_BATCH_ELEMENTS;
        if (offset != 0U) {
            PipeFence<PIPE_V, PIPE_MTE2, SYNC_EVENT_ID2>(); // 前批 VF 读完后，复用 topk IDs 缓冲。
        }
        CopyGmToUb(expertIds, topkIdsGm + offset, batchCount * static_cast<uint32_t>(sizeof(int32_t)));
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
        if (offset == 0U) {
            CollectCombineDependenciesVF<true>(expertIds, requiredGroups, batchCount, groupCount,
                                               static_cast<int32_t>(moeExpertPerRank_ * ranksPerGroup),
                                               static_cast<int32_t>(moeExpertPerRank_ * worldSize_), localGroup);
        } else {
            CollectCombineDependenciesVF<false>(expertIds, requiredGroups, batchCount, groupCount,
                                                static_cast<int32_t>(moeExpertPerRank_ * ranksPerGroup),
                                                static_cast<int32_t>(moeExpertPerRank_ * worldSize_), localGroup);
        }
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::WaitForCombineResultsReady(
    const WorkRange& tokenRange)
{
    constexpr uint32_t FULL_WAIT_ROUTES_PER_GROUP = 3U;
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    const bool serverDedup = IsCombineServerDedupEnabled();
    const uint32_t groupCount = serverDedup ? serverNum_ : worldSize_;
    if (groupCount == 1U) {
        return; // 全部结果在本卡，前置本卡会合已经保证就绪。
    }
    const uint64_t idCount = static_cast<uint64_t>(tokenRange.count) * topK_;
    // 稠密分片直接等待所有远端生产者，省去逐个扫描 top-k 路由。
    const bool waitAllRanks = idCount >= FULL_WAIT_ROUTES_PER_GROUP * groupCount;
    const uint32_t localGroup = serverDedup ? serverId_ : rankId_;
    const uint32_t ranksPerGroup = serverDedup ? rankNumPerServer_ : 1U;
    const uint32_t firstRank = serverDedup ? rankIdInServer_ : 0U;
    const uint32_t groupBytes =
        Ops::Base::CeilAlign(groupCount * static_cast<uint32_t>(sizeof(uint32_t)), static_cast<uint32_t>(ALIGN_256));
    /*
     * 低 512B 留给通信，其后依次存放 topk IDs、依赖表、epoch 和比较结果。
     * 两张表按 256B 补齐以覆盖 VF 尾读，均在 Unpermute 初始化前消费完毕。
     */
    auto* expertIds = reinterpret_cast<__ubuf__ int32_t*>(ALIGN_512);
    auto* requiredGroups = reinterpret_cast<__ubuf__ uint32_t*>(expertIds + TOPK_BATCH_ELEMENTS);
    auto* epochs = requiredGroups + groupBytes / sizeof(uint32_t);
    auto* pending = epochs + groupBytes / sizeof(uint32_t);
    if (waitAllRanks) {
        BuildAllRemoteCombineDependenciesVF(requiredGroups, groupCount, localGroup);
    } else {
        CollectSparseCombineDependencies(requiredGroups, tokenRange, groupCount, localGroup, ranksPerGroup);
    }
    auto* epochsGm =
        reinterpret_cast<__gm__ uint32_t*>(peermem.rankSync.get_ptr(commBuffer) + firstRank * PEERMEM_SYNC_SLOT_SIZE);
    PollPeerEpochs<true>(epochsGm,
                         CopyRows{static_cast<uint16_t>(groupCount), sizeof(uint32_t),
                                  static_cast<uint64_t>(ranksPerGroup) * PEERMEM_SYNC_SLOT_SIZE, sizeof(uint32_t)},
                         epochs, pending, requiredGroups, roundEpoch_);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReleaseCommunicationWindow()
{
    if constexpr (g_coreType == AIV) {
        if (subBlockIdx_ == 1U) {
            DrainOwnedRemoteChannels<false>();
        }
    }
    AllCoreBarrier(); // 本卡读取、在途 DMA 及共享专家计算均已完成。
    if constexpr (g_coreType == AIV) {
        if (subBlockIdx_ == 1U) {
            PublishOwnedEpoch(LAYERED_CONSUMED_EPOCH_OFFSET);
        }
        GM_ADDR consumed =
            params_.communication.layout.rankSync.get_ptr(params_.communication.base) + LAYERED_CONSUMED_EPOCH_OFFSET;
        for (uint32_t peer = aivCoreIdx_; peer < worldSize_; peer += blockAivNum_) {
            if (peer != rankId_) {
                WaitUntilGmFlagEquals(reinterpret_cast<__gm__ uint32_t*>(consumed + peer * PEERMEM_SYNC_SLOT_SIZE),
                                      roundEpoch_);
            }
        }
        if (subBlockIdx_ == 1U) {
            DrainOwnedRemoteChannels<true>(); // 回收释放通知的完成项后交还通道。
        }
    }
    AllCoreBarrier();
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::WaitForDispatchReadEpochs(__gm__ uint32_t* flags)
{
    // 每个中继写自己独占的 cache line。同一组的各中继相邻，可一次跨步搬入并比较轮次。
    auto* epochs = reinterpret_cast<__ubuf__ uint32_t*>(metaInfoTensor_);
    auto* pending = reinterpret_cast<__ubuf__ uint32_t*>(expertTokenNumsOutTensor_);
    PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
    PollPeerEpochs<false>(
        flags,
        CopyRows{static_cast<uint16_t>(rankNumPerServer_), sizeof(uint32_t), PEERMEM_SYNC_SLOT_SIZE, sizeof(uint32_t)},
        epochs, pending, nullptr, roundEpoch_);
}

} // namespace MegaMoeImpl
#endif // MEGA_MOE_LAYERED_SYNC_ARCH35_H
