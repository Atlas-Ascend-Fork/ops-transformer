/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_COMBINE_H
#define MEGA_MOE_LAYERED_COMBINE_H

// Internal member definitions; included by mega_moe_layered.h after the class declaration.
namespace MegaMoeImpl {

/**
 * 绑定 Combine 消费的 GMM2 输出与组同步计数地址。
 */
__aicore__ inline void UpdateCombineGlobalBuffer(GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& state,
                                                 const WorkspaceLayout& workspace, GM_ADDR workspaceBase,
                                                 uint32_t combineSyncSlotCountPerExpert)
{
    gmmAddrInfo.gmm2OutGlobal = workspace.routed.gmm2Output.get_ptr(workspaceBase);
    gmmAddrInfo.gmm2CombineSyncCounter =
        (__gm__ int32_t*)workspace.urma.sync.combineCounters.get_ptr(workspaceBase) +
        static_cast<uint64_t>(state.expertIdx) * combineSyncSlotCountPerExpert * static_cast<uint64_t>(INT_CACHELINE);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::InitCombineBuffers()
{
    if constexpr (g_coreType == AIV) {
        // Combine 仅在当前 AIV1 完成 Dispatch 张量使用后启动，并从 UB 首地址重建视图。
        // Hcomm 使用前 512 字节，随后依次放置专家累计行、metadata 和 token 临时区。
        uint32_t nAlign32 = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_32));
        uint32_t quantTokenSizeBytes = static_cast<uint32_t>(CalcCombineTokenBytes(k_, sizeof(bfloat16_t), true));
        uint32_t singleTokenBytes = nAlign32 * sizeof(bfloat16_t) + quantTokenSizeBytes;
        combineUbTensorSize_ = (singleTokenBytes * 2) / sizeof(bfloat16_t);
    }
}

// 首个专家的各来源卡累计值从 rankCounts[0] 开始。其余专家从 rankCounts[1] 开始，
// rankCounts[0] 保存前一专家最后一个来源卡的累计值，用于换算当前专家内的行号。
__aicore__ inline WorkRange GetCombineRankRange(uint32_t expertIdx, uint32_t originRank,
                                                __ubuf__ const int32_t* rankCounts)
{
    const uint32_t rankCountsOffset = expertIdx == 0U ? 0U : 1U;
    const int32_t expertStart = expertIdx == 0U ? 0 : rankCounts[0];
    const int32_t rankStart = originRank == 0U ? expertStart : rankCounts[rankCountsOffset + originRank - 1U];
    const int32_t rankEnd = rankCounts[rankCountsOffset + originRank];
    return {static_cast<uint32_t>(rankStart - expertStart), static_cast<uint32_t>(rankEnd - rankStart)};
}

// Activation 按 wave 顺序写入。回绕时，旧槽可能跨多个专家，按旧专家完整的行数定位 GMM2 完成计数。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::WaitForActivationSlots(uint64_t paddedRow,
                                                                                              uint32_t sliceRows)
{
    const auto& workspace = params_.workspace.layout;
    if (workspace.urma.waveRingRows == 0U || paddedRow < workspace.urma.waveRingRows) {
        return;
    }
    const auto buffer = params_.workspace.base;
    const auto counts = workspace.routing.recvCounts.get_ptr(buffer);
    auto* counters = workspace.urma.sync.combineCounters.template get_ptr<int32_t>(buffer);
    const uint64_t expertStride = params_.tilingData->compute.combineSyncSlotCountPerExpert * INT_CACHELINE;
    const int32_t readyTiles = static_cast<int32_t>(Ops::Base::CeilDiv(k_, L1_TILE_N));
    const uint32_t groupTarget = GetMGroupCountForRows(sliceRows, GMM1_TILE_M);
    uint32_t groupCount = 0U;
    // 每个激活 AIV 依次经过所有非空 slice。首次回绕从旧第 0 组起，此后新旧两侧推进相同组数。
    auto& old = activationReleaseCursor_;
    while (groupCount < groupTarget) {
        const uint32_t expertRows =
            GetExpertTokenCountFromWorkspace(counts, {blockIdx_, aicNum_}, moeExpertPerRank_, old.expertIdx);
        if (expertRows == 0U) {
            ++old.expertIdx;
            continue;
        }
        const auto layout = CalcGroupSyncSlotLayout(expertRows, blockNum_);
        auto* expertCounters = counters + old.expertIdx * expertStride;
        const uint32_t firstGroup = old.tokenIndexInExpert / GMM1_TILE_M;
        const uint32_t previousCount = groupCount;
        AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(expertRows, groupTarget, groupCount, old);
        for (uint32_t i = 0; i < groupCount - previousCount; ++i) {
            uint32_t firstSlot = 0U;
            uint32_t slotCount = 0U;
            GetGroupSyncSlotRange(firstGroup + i, layout, firstSlot, slotCount);
            // 每个副本都由 AIC 在旧组的每块 GMM2 输出写完后累加，各 AIV 分散读取。
            WaitUntilGmFlagAtLeast(GetCombineSyncCounterAddress(expertCounters, firstSlot + blockIdx_ % slotCount),
                                   readyTiles);
        }
    }
}

/* 处理当前专家的一段结果行，等待对应 GMM2 分组完成，再构造普通写或去重贡献请求。 */
template <TemplateMegaMoeLayeredTypeClass>
template <bool CombineServerDedup>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CombineTokensInRange(
    const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& gmm2State, uint32_t expertIdx, const WorkRange& rowRange,
    CombineBatchState& batchState)
{
    const uint8_t combineQuantMode = params_.tilingData->combineQuantMode;
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;

    uint32_t mExpert = Get<M_VALUE>(gmm2State.problemShape);
    uint32_t nTilesPerGroup = Ops::Base::CeilDiv(k_, L1_TILE_N);
    GroupSyncSlotLayout slotLayout = CalcGroupSyncSlotLayout(mExpert, blockNum_);
    __gm__ int32_t* expertCounterBase = reinterpret_cast<__gm__ int32_t*>(gmmAddrInfo.gmm2CombineSyncCounter);

    uint32_t processedCount = 0U;
    while (processedCount < rowRange.count) {
        uint32_t currentRow = rowRange.start + processedCount;
        uint32_t targetGroup = currentRow / L1_TILE_M_256;
        uint32_t firstSyncSlot = 0;
        uint32_t syncSlotCount = 0;
        GetGroupSyncSlotRange(targetGroup, slotLayout, firstSyncSlot, syncSlotCount);
        __gm__ int32_t* counterAddr = GetCombineSyncCounterAddress(expertCounterBase, firstSyncSlot);
        const int32_t readyCount = static_cast<int32_t>(nTilesPerGroup);
        if constexpr (CombineServerDedup) {
            WaitUntilGmFlagAtLeast(counterAddr, readyCount);
        } else if (GmRead(counterAddr) < readyCount) {
            // 计算尚未就绪时先发出已积累的远端写，清零后组满和范围末尾都不会重复提交。
            if (batchState.pendingTokenCount != 0U) {
                comm_.BatchCommit(batchState.batchHandle);
                batchState.pendingTokenCount = 0U;
            }
            WaitUntilGmFlagAtLeast(counterAddr, readyCount);
        }

        uint32_t groupEndRow = (targetGroup + 1U) * L1_TILE_M_256;
        groupEndRow = groupEndRow < mExpert ? groupEndRow : mExpert;
        uint32_t batchCount = groupEndRow - currentRow;
        uint32_t remainingTokens = rowRange.count - processedCount;
        batchCount = batchCount < remainingTokens ? batchCount : remainingTokens;

        // 两种模式共用同一 metadata 基址；普通 Group 与去重 Group 都自行搬入 metadata 并绑定 UB。
        GM_ADDR metaInfoAddr =
            workspace.routing.receivedTokenMetadata.get_ptr(buffer) +
            static_cast<uint64_t>(gmm2State.globalTokenStartIndex + currentRow) * META_INFO_SIZE * sizeof(int32_t);
        const uint64_t packedRow = static_cast<uint64_t>(gmm2State.globalTokenStartIndex) + currentRow;
        // gmm2PhysicalRow 是该行 GMM2 输出在 urma 环行区中的物理行：环复用 GMM2 输出时按 wave 内
        // 补齐行对 waveRingRows 取模，否则就是逻辑 packedRow。Combine 按物理行读取 GMM2 输出。
        const uint64_t gmm2PhysicalRow =
            params_.tilingData->compute.ring.gmm2 ?
                workspace.urma.GetWavePhysicalRow(packedRow, gmm2State.paddedTokenStartIndex + currentRow) :
                packedRow;
        if constexpr (CombineServerDedup) {
            CombineImpl::CombineServerDedupTokenGroup(static_cast<uint32_t>(gmm2PhysicalRow), batchCount, k_, expertIdx,
                                                      rankId_, gmmAddrInfo.gmm2OutGlobal, metaInfoAddr, params_, comm_,
                                                      batchState);
        } else {
            CombineImpl::CombineTokenGroup(combineQuantMode, static_cast<uint32_t>(gmm2PhysicalRow), batchCount, k_,
                                           rankId_, gmmAddrInfo.gmm2OutGlobal, metaInfoAddr, combineUbTensorSize_,
                                           params_, comm_, batchState);
        }
        processedCount += batchCount;
    }
}

/*
 * 处理当前专家发往实际 targetRank 的结果，waveExpertRows 为本次 wave 覆盖的专家内行范围。
 * 普通模式处理该输入卡；Server 去重模式处理各 Server 中与中继同编号的原始输入卡。
 */
template <TemplateMegaMoeLayeredTypeClass>
template <bool CombineServerDedup>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CombineTokensOfExpert(
    const GMMAddrInfo& gmmAddrInfo, const ExpertLoopState& gmm2State, uint32_t expertIdx,
    const WorkRange& waveExpertRows, CombineBatchState& batchState)
{
    auto* rankCounts = reinterpret_cast<__ubuf__ int32_t*>(ALIGN_512);
    const uint64_t firstCount = static_cast<uint64_t>(expertIdx) * worldSize_;
    const uint32_t previousCount = expertIdx == 0U ? 0U : 1U;
    // 同一目标、同一专家的所有来源卡共用此行，覆盖前等待上个专家的标量读取结束。
    PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID1>();
    CopyGmToUb(rankCounts, cumsumGm_ + (firstCount - previousCount),
               (worldSize_ + previousCount) * static_cast<uint32_t>(sizeof(int32_t)),
               GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID1>();

    const uint32_t targetRank = batchState.dstRankId;
    // 处理当前专家中属于一张原始输入卡的结果，共用当前实际目标通道的批次。
    auto combineTokensFromRank = [&](uint32_t originRank) __attribute__((cce_aicore))
    {
        // 两个范围都从当前专家的第 0 行计数，仅发送本 wave 中属于该来源卡的行。
        const WorkRange originRankRows = GetCombineRankRange(expertIdx, originRank, rankCounts);
        const WorkRange rowsToSend = IntersectWorkRanges(originRankRows, waveExpertRows);
        if (rowsToSend.count != 0U) {
            batchState.hasRows = true;
            CombineTokensInRange<CombineServerDedup>(gmmAddrInfo, gmm2State, expertIdx, rowsToSend, batchState);
        }
    };
    if constexpr (!CombineServerDedup) {
        combineTokensFromRank(targetRank);
        return;
    }

    // 本 Server 中继负责各 Server 内与其同编号的原始输入卡。
    const uint32_t rankInServer = targetRank % rankNumPerServer_;
    for (uint32_t originServer = 0; originServer < serverNum_; ++originServer) {
        const uint32_t originRank = originServer * rankNumPerServer_ + rankInServer;
        if (originRank < worldSize_) {
            combineTokensFromRank(originRank);
        }
    }
}

/*
 * 向实际 targetRank 提交指定范围的 Combine；保留完整专家状态，并逐专家裁剪行范围。
 * 同一通道的请求可跨专家和输入卡积累，满批提交，范围结束时提交尾批。
 */
template <TemplateMegaMoeLayeredTypeClass>
template <bool CombineServerDedup>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessCombineToTargetRank(
    ExpertLoopState waveBeginState, const ExpertTokenRange& range, uint32_t targetRank)
{
    CombineBatchState batchState{};
    batchState.dstRankId = targetRank;
    if (targetRank != rankId_) {
        Channel channel = comm_.GetChannel(targetRank);
        batchState.batchHandle = comm_.MakeBatchHandle(channel, GetRankWinAddrWithOffset(targetRank, 0));
    }
    // 复用 Dispatch 或激活的 UB 前，等待上阶段的搬出完成。
    PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID1>();
    ExpertLoopState combineState = waveBeginState;
    GMMAddrInfo combineAddrInfo{};
    const uint32_t expertBegin = range.begin.expertIdx;
    const uint32_t expertEnd = range.end.expertIdx + (range.end.tokenIndexInExpert != 0U ? 1U : 0U);
    for (uint32_t expertIdx = expertBegin; expertIdx < expertEnd; ++expertIdx) {
        const uint32_t rowBegin = expertIdx == expertBegin ? range.begin.tokenIndexInExpert : 0U;
        // 首专家从中间行继续时，waveBeginState 已保留该专家的完整形状及基址。
        if (rowBegin == 0U) {
            const BlockWorkspaceContext countWorkspace{blockIdx_, aicNum_};
            const uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
                params_.workspace.layout.routing.recvCounts.get_ptr(params_.workspace.base), countWorkspace,
                moeExpertPerRank_, expertIdx);
            UpdateExpertLoopState(combineState, expertIdx, expertTokenCount);
            if (expertTokenCount == 0U) {
                continue;
            }
        }
        const uint32_t expertRows = Get<M_VALUE>(combineState.problemShape);
        const uint32_t rowEnd = expertIdx == range.end.expertIdx ? range.end.tokenIndexInExpert : expertRows;
        if (rowBegin >= rowEnd) {
            continue;
        }
        // Combine 按消费范围绑定 GMM2 输出与组同步计数，地址由累计行数和专家序号直接计算。
        UpdateCombineGlobalBuffer(combineAddrInfo, combineState, params_.workspace.layout, params_.workspace.base,
                                  static_cast<uint32_t>(params_.tilingData->compute.combineSyncSlotCountPerExpert));
        CombineTokensOfExpert<CombineServerDedup>(combineAddrInfo, combineState, expertIdx,
                                                  WorkRange{rowBegin, rowEnd - rowBegin}, batchState);
    }
    // 本 wave 对当前目标卡的所有写已完成，统一在此释放 Combine 读 epoch 并补交尾批。
    ReleaseCombineReadEpochs<CombineServerDedup>(range, targetRank, batchState);
}

/*
 * 完成当前 wave 对当前目标卡的结尾工作：wave 会被后续回绕复用时，对非本地且有行的目标卡用同一
 * 批次做强保序尾读再 BatchCommit，确保本 wave 的写读完源行后才更新 epoch；本地目标或无行时
 * 直接写本地 epoch。未进入释放路径时补交剩余尾批。
 * 尾读必须在本 wave 全部写之后、同一 batch/归属核/注册窗口/发送队列内入队，顺序不能调整。
 */
template <TemplateMegaMoeLayeredTypeClass>
template <bool CombineServerDedup>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReleaseCombineReadEpochs(
    const ExpertTokenRange& range, uint32_t targetRank, CombineBatchState& batchState)
{
    bool epochReleased = false;
#if defined(MEGA_MOE_ARCH35_DEVICE)
    if constexpr (!CombineServerDedup) {
        const uint32_t wave = static_cast<uint32_t>(range.begin.paddedTokenIndex / GMM1_TILE_M) / mGroupsPerWave_;
        if (wave < recycledCombineWaves_) {
            epochReleased = true;
            GM_ADDR flags =
                params_.workspace.layout.urma.GetCombineReadEpochs(params_.workspace.base, wave, worldSize_);
            auto* released = reinterpret_cast<__gm__ uint32_t*>(flags + targetRank * PEERMEM_SYNC_SLOT_SIZE);
            if (targetRank != rankId_ && batchState.hasRows) {
                /*
                 * 尾读与本 wave 的所有写共用归属核、注册窗口及发送队列。
                 * 即使先前满批已经提交，强保序尾读也在这些写读完源行后才更新本地 epoch。
                 * 量化 Combine 的打包记录先由 MTE3 原地写回 GMM2 行，再由同一队列的 WQE 读出；
                 * 尾读在它们之后入队，因此 epoch 释放点已覆盖量化发送尾部。Dispatch 回绕
                 * 提交等待的正是该 epoch（见 SubmitAfterCombineReads），而不是旧组的激活就绪。
                 */
                const auto offset = params_.communication.layout.rankSync.offsetBytes +
                                    rankId_ * PEERMEM_SYNC_SLOT_SIZE + LAYERED_ROUTE_INDEX_EPOCH_OFFSET;
                comm_.ReadStrongNbiWithCqe(batchState.batchHandle, reinterpret_cast<GM_ADDR>(released),
                                           GetRankWinAddrWithOffset(targetRank, offset), sizeof(uint32_t));
                comm_.BatchCommit(batchState.batchHandle);
            } else {
                if (batchState.hasRows) {
                    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>(); // 等待本卡搬运或量化读完源行。
                }
                GmWrite(released, roundEpoch_);
            }
        }
    }
#endif
    if (!epochReleased && targetRank != rankId_ && batchState.pendingTokenCount != 0U) {
        comm_.BatchCommit(batchState.batchHandle);
        batchState.pendingTokenCount = 0U;
    }
}

/* 按实际目标卡分配当前范围的 Combine；去重模式的目标为本 Server 内中继，普通模式为源卡。 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ProcessCombineTokenRange(
    const ExpertLoopState& waveBeginState, const ExpertTokenRange& range)
{
    const uint32_t expertBegin = range.begin.expertIdx;
    const uint32_t expertEnd = range.end.expertIdx + (range.end.tokenIndexInExpert != 0U ? 1U : 0U);
    if (expertBegin >= expertEnd) {
        return;
    }

    // 每个实际目标卡在当前范围内共用批次；普通模式回源卡，去重模式发往本 Server 中继。
    const bool combineServerDedup = IsCombineServerDedupEnabled();
    const WorkRange targetRange =
        combineServerDedup ? WorkRange{serverId_ * rankNumPerServer_, rankNumPerServer_} : WorkRange{0U, worldSize_};
    for (uint32_t targetRank = targetRange.start;
         targetRank < targetRange.start + targetRange.count && targetRank < worldSize_; ++targetRank) {
        if (!IsChannelOwner(targetRank)) {
            continue;
        }
        if (combineServerDedup) {
            ProcessCombineToTargetRank<true>(waveBeginState, range, targetRank);
        } else {
            ProcessCombineToTargetRank<false>(waveBeginState, range, targetRank);
        }
    }
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_LAYERED_COMBINE_H
