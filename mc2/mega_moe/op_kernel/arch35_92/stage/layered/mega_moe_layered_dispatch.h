/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_DISPATCH_H
#define MEGA_MOE_LAYERED_DISPATCH_H

#include "../../mega_moe_vf/mega_moe_layered_vf.h"

// Internal member definitions; included by mega_moe_layered.h after the class declaration.
namespace MegaMoeImpl {

// 256 条数据 WQE 后另有一条强保序的 4 B flag 读。
static_assert(LAYERED_HCOMM_BATCH_WQE_CAPACITY >= L1_TILE_M_256 + 1U,
              "Layered Hcomm UB must hold a group and its flag");

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::InitDispatchLayout(
    const MegaMoeTilingData* tilingData)
{
    routeIndexTypeBytes_ = tilingData->topkIndexTypeBytes;
    routeIndexSlotBytes_ = CalcLayeredRouteSlotBytes(tilingData->compute.numMaxTokensPerRank, tilingData->compute.topK);
    mxQuantScaleNumAlignPerToken_ = Ops::Base::CeilDiv(k_, static_cast<uint32_t>(ALIGN_32));
    const auto record = CalcTokenScaleLayout(k_, tilingData->compute.dispatchInputStorage, topK_,
                                             RecordHasWeights(tilingData->isTopkWeightsPrefetch));
    mxQuantTokenAlignBytes_ = static_cast<uint32_t>(record.dataBytes);
    mxQuantScaleAlignBytes_ = static_cast<uint32_t>(record.weightOffsetBytes - record.dataBytes);
    weightAlignBytes_ = static_cast<uint32_t>(record.weightBytes);
    mxQuantTokenScaleAlignBytes_ = static_cast<uint32_t>(record.tokenScaleBytes);
    relayRecordBytes_ = static_cast<uint32_t>(CalcRelayRecordStride(record.tokenScaleBytes));
    dispatchRelayQueueBytesPerServer_ =
        static_cast<uint64_t>(ALIGN_32) + static_cast<uint64_t>(m_) * DISPATCH_RELAY_QUEUE_ENTRY_BYTES;
    // 保留 GM 快照原有行宽，来源级 ready 轮询只使用行首一个 uint64_t。
    uint64_t flagSnapshotBytes = static_cast<uint64_t>(DISPATCH_RECEIVE_BATCH_TOKEN_CAPACITY) * sizeof(uint64_t);
    dispatchRelayFlagSnapshotBytesPerBlock_ = Ops::Base::CeilAlign(flagSnapshotBytes, static_cast<uint64_t>(ALIGN_512));
}

// 每个 AIV 推进自己的同步计数。通知与批末 flag 读使用同一轮次。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint32_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::AdvanceRankSyncRound()
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    auto* syncCount = reinterpret_cast<__gm__ uint32_t*>(peermem.syncCount.get_ptr(commBuffer) +
                                                         aivCoreIdx_ * PEERMEM_SYNC_SLOT_SIZE);
    const uint32_t syncRound = GmRead(syncCount) + 1U;
    GmWrite(syncCount, syncRound);
    GmDataBarrier(); // 通信引擎读取本核通知槽前，确保旁路 GM 写已完成。
    return syncRound;
}

/*
 * 绑定二级接收的复制缓冲、专家计数暂存区和后续 metadata 的 UB 起点。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::InitDispatchReceiveScratch(
    uint32_t copyBufferUbOffset, uint32_t copyBufferTotalBytes, uint32_t expertCountBufferBytes)
{
    copyBufferBase_ = reinterpret_cast<__ubuf__ uint8_t*>(copyBufferUbOffset);
    // 每专家一个裁剪后的 int32 count，供 workspace 和 wave 规划使用，按 32B 对齐。
    const uint32_t expertCountUbOffset = copyBufferUbOffset + copyBufferTotalBytes;
    expertTokenNumsOutTensor_ = reinterpret_cast<__ubuf__ int32_t*>(expertCountUbOffset);
    // 后续 Dispatch 接收从该地址申请 metadata 临时区。
    ubBufferUsedAddr_ = expertCountUbOffset + expertCountBufferBytes;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::DispatchBuffInit()
{
    if constexpr (g_coreType == AIC) {
        return;
    }

    // Hcomm 后依次放接收索引、count 前缀和、本地 token 复制缓冲和 metadata。
    const uint32_t cumsumInfoTensorAddr = ALIGN_512 + DISPATCH_RECEIVE_BATCH_TOKEN_CAPACITY * routeIndexTypeBytes_;
    const uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        worldSize_ * moeExpertPerRank_ * static_cast<uint32_t>(sizeof(int32_t)), static_cast<uint32_t>(ALIGN_32));
    cumsumInfoTensor_ = reinterpret_cast<__ubuf__ int32_t*>(cumsumInfoTensorAddr);
    const uint32_t copyBufferUbOffset = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    const uint32_t copyBufferTotalBytes = DISPATCH_COPY_BUFFER_COUNT * mxQuantTokenScaleAlignBytes_;
    const uint32_t expertCountBufferBytes = Ops::Base::CeilAlign(
        moeExpertPerRank_ * static_cast<uint32_t>(sizeof(int32_t)), static_cast<uint32_t>(ALIGN_32));
    InitDispatchReceiveScratch(copyBufferUbOffset, copyBufferTotalBytes, expertCountBufferBytes);
}

// =================================================================================================
// DispatchPrepareBuffInit：一级 Dispatch 前置量化使用的双缓冲。
// 仅绑定 UB 地址，调用方负责与清零、mask 及后续计算之间的复用依赖。
// =================================================================================================
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::DispatchPrepareBuffInit()
{
    if constexpr (g_coreType == AIC) {
        return;
    }

    uint32_t xInTensorSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);
    uint32_t xInTensorAddr1 = ALIGN_512;
    uint32_t xInTensorAddr2 = xInTensorAddr1 + xInTensorSize;
    xInTensor1_ = reinterpret_cast<__ubuf__ bfloat16_t*>(xInTensorAddr1);
    xInTensor2_ = reinterpret_cast<__ubuf__ bfloat16_t*>(xInTensorAddr2);

    uint32_t mxTempTensorAddr = xInTensorAddr2 + xInTensorSize;
    mxTempTensor_ = reinterpret_cast<__ubuf__ uint16_t*>(mxTempTensorAddr);

    uint32_t xOutTensorSize = mxQuantTokenScaleAlignBytes_;
    uint32_t xOutTensorAddr1 = mxTempTensorAddr + MX_QUANT_TEMP_UB_BYTES;
    uint32_t xOutTensorAddr2 = xOutTensorAddr1 + xOutTensorSize;
    xOutTensor1_ = reinterpret_cast<__ubuf__ ActivationType*>(xOutTensorAddr1);
    xOutTensor2_ = reinterpret_cast<__ubuf__ ActivationType*>(xOutTensorAddr2);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint32_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GetResetBatchElements() const
{
    const auto& workspace = params_.workspace.layout;
    // 工作区统一管理连续排布的 Activation、Dispatch、计数和 Combine 标志。
    uint64_t totalFlagInt32 = (workspace.reset.flags.sizeBytes / SIZE_INT_32);
    int64_t tokenGroupResetSize = static_cast<int64_t>(moeExpertPerRank_) * blockAivNum_ * INT_CACHELINE;
    totalFlagInt32 = (static_cast<int64_t>(totalFlagInt32) > tokenGroupResetSize) ?
                         static_cast<int64_t>(totalFlagInt32) :
                         tokenGroupResetSize;
    uint32_t resetNumPerCore = Ops::Base::CeilDiv(totalFlagInt32, static_cast<uint64_t>(blockAivNum_));
    const uint32_t elements = resetNumPerCore < DISPATCH_RESET_BATCH ? resetNumPerCore : DISPATCH_RESET_BATCH;
    return Ops::Base::CeilAlign(elements, static_cast<uint32_t>(INT32_PER_256B));
}

// ===============================================================================================
// ResetState：准备零缓冲，清理本卡计算同步标志、通信队列及 ready 状态。
// ===============================================================================================
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ResetState()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    const AivJobContext job{aivCoreIdx_, blockAivNum_};

    const uint32_t resetElements = GetResetBatchElements();
    auto* zerosUb = reinterpret_cast<__ubuf__ int32_t*>(COMM_WORK_UB_LIMIT - resetElements * sizeof(int32_t));
    // 槽按轮次初始化。取反保证轮次回绕到 0 时也能区分尚未完成的读。
    FillUbVF(zerosUb, static_cast<int32_t>(~roundEpoch_), resetElements);
    PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
    const auto slotCount = static_cast<uint32_t>(workspace.urma.dispatchReadEpochs.sizeBytes / PEERMEM_SYNC_SLOT_SIZE);
    const WorkRange slots = GetBalancedWorkRange(slotCount, job);
    ResetWorkspaceRegionWithStride(slots, workspace.urma.dispatchReadEpochs.get_ptr(buffer), PEERMEM_SYNC_SLOT_SIZE,
                                   zerosUb, resetElements);
    PipeFence<PIPE_MTE3, PIPE_V, SYNC_EVENT_ID2>();
    FillUbVF(zerosUb, int32_t{0}, resetElements);
    PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
    ResetWorkspaceRegion<1>(job, workspace.sync.activationReady.get_ptr(buffer),
                            (workspace.reset.flags.sizeBytes / SIZE_INT_32), resetElements, zerosUb);

    // CCL ready 区连续清零；普通模式的两个 Combine ready 区大小为 0。
    const auto readyBytes =
        peermem.dispatchFlag.sizeBytes + peermem.sourceReady.sizeBytes + peermem.contributionReady.sizeBytes;
    const auto readyRange = GetBalancedWorkRange(static_cast<int32_t>(readyBytes / sizeof(int32_t)), job);
    ResetWorkspaceRegion(readyRange, peermem.dispatchFlag.get_ptr(commBuffer), resetElements, zerosUb);
    // Server Combine 的连续 token 状态区。
    if (IsCombineServerDedupEnabled()) {
        // 仅清两组列表的行头。普通 Combine 发送通知前会完整写入队列头。
        const WorkRange servers = GetBalancedWorkRange(serverNum_, job);
        ResetWorkspaceRegionWithStride(servers, workspace.urma.relaySendQueue.get_ptr(buffer),
                                       dispatchRelayQueueBytesPerServer_, zerosUb, resetElements);
        ResetWorkspaceRegionWithStride(
            servers, workspace.urma.serverCombine.tokenIds.get_ptr(buffer),
            CalcServerCombineTokenListStrideBytes(params_.tilingData->compute.numMaxTokensPerRank), zerosUb,
            resetElements);
        const auto completedCountRange =
            GetBalancedWorkRange(static_cast<int32_t>(workspace.reset.serverCombine.sizeBytes / sizeof(int32_t)), job);
        ResetWorkspaceRegion(completedCountRange, workspace.urma.serverCombine.completedCounts.get_ptr(buffer),
                             resetElements, zerosUb);
    }
}

// ======================================================================
// LoadTopkWeightsToUb：topk 权重在激活量化阶段同步计算或 Server Combine 携带权重，否则仅做 MTE2_V 同步
// ======================================================================
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::LoadTopkWeightsToUb(
    __ubuf__ ActivationType* xOutTensor, int32_t currentOffset, int32_t index, TEventID event)
{
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    if (RecordHasWeights(TopkWeightsPrefetch)) {
        QuantProcessConfig config{mxQuantTokenAlignBytes_, mxQuantScaleAlignBytes_, mxQuantTokenScaleAlignBytes_,
                                  mxQuantScaleNumAlignPerToken_};
        QuantProcessScratch<ActivationType> scratch{};
        scratch.mxTempTensor = mxTempTensor_;
        uint32_t tokenIndex = currentOffset + index;
        GM_ADDR tokenTopkWeightsAddr =
            params_.probsGmAddr + static_cast<uint64_t>(tokenIndex) * topK_ * sizeof(TopkWeightsType);
        PrefetchTopkWeights<TopkWeightsType>(tokenTopkWeightsAddr, topK_, config, scratch, xOutTensor, event);
    } else {
        // 未启用 topk 权重在激活量化阶段同步计算时，此事件仍等待输入 token 搬入。
        PipeNotify<PIPE_MTE2, PIPE_V>(event);
        PipeWait<PIPE_MTE2, PIPE_V>(event);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint64_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::DispatchRelayQueueServerOffset(
    uint32_t targetServer) const
{
    return static_cast<uint64_t>(targetServer) * dispatchRelayQueueBytesPerServer_;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint64_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::RelayTokenOffset(uint32_t sourceServer,
                                                                                            uint32_t tokenId) const
{
    return (static_cast<uint64_t>(sourceServer) *
                static_cast<uint64_t>(params_.tilingData->compute.numMaxTokensPerRank) +
            tokenId) *
           static_cast<uint64_t>(relayRecordBytes_);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint64_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::RelayFlagOffset(uint32_t sourceServer,
                                                                                           uint32_t tokenId) const
{
    if (IsCombineServerDedupEnabled()) {
        return sourceServer * CalcServerCombineReadyRowBytes(params_.tilingData->compute.numMaxTokensPerRank) +
               static_cast<uint64_t>(tokenId) * sizeof(uint64_t);
    }
    return (static_cast<uint64_t>(sourceServer) *
                static_cast<uint64_t>(params_.tilingData->compute.numMaxTokensPerRank) +
            tokenId) *
           sizeof(uint64_t);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::QuantizeTokenInUb(
    __ubuf__ bfloat16_t* input, __ubuf__ ActivationType* output, __ubuf__ uint16_t* scratch)
{
    __ubuf__ bfloat16_t* srcAddr = reinterpret_cast<__ubuf__ bfloat16_t*>(input);
    __ubuf__ uint16_t* maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scratch);
    __ubuf__ uint16_t* halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(
        (scratch + (Ops::Base::CeilAlign(mxQuantScaleNumAlignPerToken_, static_cast<uint32_t>(ALIGN_32)))));
    __ubuf__ int8_t* outDataAddr = reinterpret_cast<__ubuf__ int8_t*>(output);
    __ubuf__ uint16_t* mxScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>((output + (mxQuantTokenAlignBytes_)));
    Quant::ComputeMaxExp(srcAddr, maxExpAddr, k_);
    Quant::ComputeScale<QuantOutType>(maxExpAddr, mxScaleAddr, halfScaleAddr, mxQuantScaleNumAlignPerToken_);
    if constexpr (QuantMode == E2M1_QUANT) {
        Quant::ComputeFp4Data<bfloat16_t, QuantOutType, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            srcAddr, halfScaleAddr, outDataAddr, k_);
    } else {
        Quant::ComputeFp8Data<bfloat16_t, QuantOutType, AscendC::RoundMode::CAST_TRUNC, AscendC::RoundMode::CAST_RINT>(
            srcAddr, halfScaleAddr, outDataAddr, k_);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::QuantizeLocalTokensToRelay()
{
    const auto& peermem = params_.communication.layout;
    WorkRange tokenRange = GetBalancedWorkRange(m_, {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_});
    uint32_t tokenNumInCore = tokenRange.count;
    uint32_t tokenStart = tokenRange.start;
    if (tokenNumInCore == 0U) {
        return;
    }

    __gm__ bfloat16_t* inputGm = nullptr;
    __gm__ uint8_t* quantOutputGm = nullptr;
    inputGm = reinterpret_cast<__gm__ bfloat16_t*>(params_.aGmAddr) + static_cast<uint64_t>(tokenStart) * k_;

    PipeNotify<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    PipeNotify<PIPE_MTE3, PIPE_MTE2>(EVENT_ID1);
    for (uint32_t index = 0U; index < tokenNumInCore; ++index) {
        bool useFirstBuffer = (index & 1U) == 0U;
        TEventID event = useFirstBuffer ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ bfloat16_t* xInTensor = useFirstBuffer ? xInTensor1_ : xInTensor2_;
        __ubuf__ ActivationType* xOutTensor = useFirstBuffer ? xOutTensor1_ : xOutTensor2_;
        uint32_t tokenIdx = tokenStart + index;

        PipeWait<PIPE_MTE3, PIPE_MTE2>(event);
        CopyGmToUb(xInTensor, (inputGm + (static_cast<uint64_t>(index) * k_)),
                   static_cast<uint16_t>(k_ * sizeof(bfloat16_t)), GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
        LoadTopkWeightsToUb(xOutTensor, tokenStart, index, event);

        QuantizeTokenInUb(xInTensor, xOutTensor, mxTempTensor_);

        PipeNotify<PIPE_V, PIPE_MTE3>(event);
        PipeWait<PIPE_V, PIPE_MTE3>(event);
        uint64_t relayOffset = RelayTokenOffset(serverId_, tokenIdx);
        GM_ADDR recordAddr = GetRankWinAddrWithOffset(rankId_, peermem.dispatchReceive.offsetBytes) + relayOffset;
        quantOutputGm = reinterpret_cast<__gm__ uint8_t*>(recordAddr);
        __ubuf__ uint8_t* xOutBytesTensor = reinterpret_cast<__ubuf__ uint8_t*>(xOutTensor);
        CopyUbToGm(quantOutputGm, xOutBytesTensor, mxQuantTokenScaleAlignBytes_);
        PipeNotify<PIPE_MTE3, PIPE_MTE2>(event);
    }
    PipeWait<PIPE_MTE3, PIPE_MTE2>(EVENT_ID0);
    PipeWait<PIPE_MTE3, PIPE_MTE2>(EVENT_ID1);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::EnqueueDispatchRelayToken(uint32_t targetServer,
                                                                                                 uint32_t tokenIdx)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    GM_ADDR queueBase = workspace.urma.relaySendQueue.get_ptr(buffer) + DispatchRelayQueueServerOffset(targetServer);
    __gm__ int32_t* countPtr = reinterpret_cast<__gm__ int32_t*>(queueBase);
    int32_t slotIdx = AtomicAdd(countPtr, int32_t(1));
    uint64_t metaOffset = ALIGN_32 + static_cast<uint64_t>(slotIdx) * DISPATCH_RELAY_QUEUE_ENTRY_BYTES;
    __gm__ int32_t* metaPtr = reinterpret_cast<__gm__ int32_t*>(queueBase + metaOffset);
    GmWrite(metaPtr, static_cast<int32_t>(tokenIdx));
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::EnqueueDispatchRelayCandidates(
    const LocalTensor<uint32_t>& masks, const WorkRange& tokenRange, const WorkRange& serverRange)
{
    constexpr uint32_t ROW_ELEMENTS = AscendC::GetVecLen() / sizeof(int32_t);
    for (uint32_t token = 0; token < tokenRange.count; ++token) {
        for (uint32_t index = 0; index < serverRange.count; ++index) {
            uint32_t bitmapValue = masks.GetValue(token * ROW_ELEMENTS + index);
            if (bitmapValue == 0U) {
                continue;
            }
            EnqueueDispatchRelayToken(serverRange.start + index, tokenRange.start + token);
        }
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint32_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::TransposeDispatchRelayBitmaps(
    const LocalTensor<uint32_t>& masks, const LocalTensor<uint32_t>& transposedMasks, uint32_t tokenCount)
{
    constexpr uint32_t ROW_ELEMENTS = AscendC::GetVecLen() / sizeof(uint32_t);
    constexpr uint32_t BLOCK_ELEMENTS = ALIGN_32 / sizeof(uint32_t);
    const uint32_t alignedCount = Ops::Base::CeilAlign(tokenCount, BLOCK_ELEMENTS);
    // 场景 13：[1, alignedCount, 64] -> [1, 64, alignedCount]，每个 Server 行首按 32B 对齐。
    ConfusionTransposeTiling tiling{};
    tiling.param0 = 1U;
    tiling.param1 = alignedCount;
    tiling.param2 = ROW_ELEMENTS;
    // 021 路径使用独立的目标 UB 视图，避免无 scratch 重载申请栈缓冲。
    Transpose<uint32_t>(transposedMasks, masks, transposedMasks.template ReinterpretCast<uint8_t>(),
                        TransposeType::TRANSPOSE_ND2ND_021, tiling);
    return alignedCount;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PublishDispatchRelayBitmaps(
    const LocalTensor<uint32_t>& masks, const WorkRange& tokenRange, const WorkRange& serverRange, uint32_t rowElements)
{
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    // GM 保留 8B ready 槽；Compact 只写低 32 位，高位由入口整区清零保证。
    __gm__ uint32_t* readyGlobal = nullptr;
    for (uint32_t index = 0; index < serverRange.count; ++index) {
        const uint32_t server = serverRange.start + index;
        readyGlobal = reinterpret_cast<__gm__ uint32_t*>(peermem.sourceReady.get_ptr(commBuffer) +
                                                         RelayFlagOffset(server, tokenRange.start));
        CopyUbToGm(readyGlobal, reinterpret_cast<__ubuf__ uint32_t*>((masks[index * rowElements]).GetPhyAddr()),
                   CopyRows{static_cast<uint16_t>(tokenRange.count), sizeof(uint32_t),
                            (sizeof(uint32_t)) + (sizeof(uint32_t)), sizeof(uint32_t)});
        if (server == serverId_) {
            readyGlobal = reinterpret_cast<__gm__ uint32_t*>(peermem.dispatchFlag.get_ptr(commBuffer) +
                                                             RelayFlagOffset(server, tokenRange.start));
            CopyUbToGm(readyGlobal, reinterpret_cast<__ubuf__ uint32_t*>((masks[index * rowElements]).GetPhyAddr()),
                       CopyRows{static_cast<uint16_t>(tokenRange.count), sizeof(uint32_t),
                                (sizeof(uint32_t)) + (sizeof(uint32_t)), sizeof(uint32_t)});
        }
    }
}

/*
 * 只有 Server 去重需要建表。按本架构的 UB 预算预留三块缓冲，
 * 将按 token 产生的位图转为按 Server 连续排列，再由 MTE3 批量搬出。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareDispatchRelayQueues(
    const AivJobContext& job)
{
    constexpr uint32_t ROW_ELEMENTS = AscendC::GetVecLen() / sizeof(int32_t);
    constexpr uint32_t ROW_BYTES = ROW_ELEMENTS * sizeof(int32_t);
    constexpr uint32_t BLOCK_ELEMENTS = ALIGN_32 / sizeof(uint32_t);
    constexpr uint32_t BATCH_TOKENS =
        (COMM_WORK_UB_LIMIT - ALIGN_512) / (3U * ROW_BYTES) / BLOCK_ELEMENTS * BLOCK_ELEMENTS;
    static_assert(BATCH_TOKENS > 0U && BATCH_TOKENS <= UINT16_MAX);
    constexpr uint32_t BUFFER_BYTES = BATCH_TOKENS * ROW_BYTES;
    LocalTensor<int32_t> topkIds(TPosition::VECCALC, ALIGN_512, BATCH_TOKENS * ROW_ELEMENTS);
    LocalTensor<uint32_t> masks(TPosition::VECCALC, ALIGN_512 + BUFFER_BYTES, BATCH_TOKENS * ROW_ELEMENTS);
    LocalTensor<uint32_t> transposedMasks(TPosition::VECCALC, ALIGN_512 + 2U * BUFFER_BYTES,
                                          BATCH_TOKENS * ROW_ELEMENTS);
    BuildDispatchRelayQueues(topkIds, masks, transposedMasks, GetBalancedWorkRange(m_, job), BATCH_TOKENS);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::LoadDispatchTopkIds(
    const LocalTensor<int32_t>& topkIds, const WorkRange& batchRange)
{
    auto* ids =
        reinterpret_cast<__gm__ int32_t*>(params_.expertIdxGmAddr) + static_cast<uint64_t>(batchRange.start) * topK_;
    auto* dst = reinterpret_cast<__ubuf__ int32_t*>(topkIds.GetPhyAddr());
    const uint32_t rowBytes = topK_ * sizeof(int32_t);
    // V 读完上一批后复用 UB。GM 每行紧排 topK 个 ID，UB 每行占一个向量。
    PipeWait<PIPE_V, PIPE_MTE2>(static_cast<event_t>(SYNC_EVENT_ID2));
    CopyGmToUb(dst, ids, CopyRows{static_cast<uint16_t>(batchRange.count), rowBytes, rowBytes, AscendC::GetVecLen()});
    PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::BuildDispatchRelayQueues(
    const LocalTensor<int32_t>& topkIds, const LocalTensor<uint32_t>& masks,
    const LocalTensor<uint32_t>& transposedMasks, const WorkRange& tokenRange, uint32_t batchTokens)
{
    constexpr uint32_t ROW_ELEMENTS = AscendC::GetVecLen() / sizeof(int32_t);
    // 预置缓冲可用事件，循环内固定消费并补回。
    PipeNotify<PIPE_S, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
    PipeNotify<PIPE_V, PIPE_MTE2>(static_cast<event_t>(SYNC_EVENT_ID2));
    PipeNotify<PIPE_MTE3, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
    for (uint32_t tokenOffset = 0; tokenOffset < tokenRange.count; tokenOffset += batchTokens) {
        const uint32_t remaining = tokenRange.count - tokenOffset;
        const WorkRange batchRange{tokenRange.start + tokenOffset, remaining < batchTokens ? remaining : batchTokens};
        LoadDispatchTopkIds(topkIds, batchRange);
        for (uint32_t serverStart = 0; serverStart < serverNum_; serverStart += ROW_ELEMENTS) {
            const WorkRange serverRange{
                serverStart, (serverNum_ - serverStart < ROW_ELEMENTS) ? serverNum_ - serverStart : ROW_ELEMENTS};
            // 覆盖 masks 前，等待标量读取结束。
            PipeWait<PIPE_S, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
            BuildDispatchRelayCandidatesByServerVF(
                reinterpret_cast<__ubuf__ int32_t*>(topkIds.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()), batchRange.count, topK_,
                static_cast<int32_t>(worldSize_ * moeExpertPerRank_),
                static_cast<int32_t>(moeExpertPerRank_ * rankNumPerServer_), serverRange.start, serverRange.count);
            PipeNotify<PIPE_V, PIPE_S>(static_cast<event_t>(SYNC_EVENT_ID2));
            // 当前 VF 可与上段搬出重叠；仅转置覆盖输出前等待上段 MTE3 读完。
            PipeWait<PIPE_MTE3, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
            // 在 V 流水内转置当前 VF 的输出。
            const uint32_t rowElements = TransposeDispatchRelayBitmaps(masks, transposedMasks, batchRange.count);
            PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
            PublishDispatchRelayBitmaps(transposedMasks, batchRange, serverRange, rowElements);
            PipeNotify<PIPE_MTE3, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
            PipeWait<PIPE_V, PIPE_S>(static_cast<event_t>(SYNC_EVENT_ID2));
            EnqueueDispatchRelayCandidates(masks, batchRange, serverRange);
            PipeNotify<PIPE_S, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
        }
        PipeNotify<PIPE_V, PIPE_MTE2>(static_cast<event_t>(SYNC_EVENT_ID2));
    }
    // 回收最后一轮可用事件；空 token 区间也回收入口预置事件。
    PipeWait<PIPE_V, PIPE_MTE2>(static_cast<event_t>(SYNC_EVENT_ID2));
    PipeWait<PIPE_S, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
    PipeWait<PIPE_MTE3, PIPE_V>(static_cast<event_t>(SYNC_EVENT_ID2));
    // 通信消费前的写回完成由调用方的全 AIV 会合保证。
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PublishLocalDispatchRelayCount()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    const uint32_t capacity = static_cast<uint32_t>(params_.tilingData->compute.numMaxTokensPerRank);
    auto countPtr = reinterpret_cast<__gm__ int32_t*>(workspace.urma.relaySendQueue.get_ptr(buffer) +
                                                      DispatchRelayQueueServerOffset(serverId_));
    const uint64_t encodedCount = static_cast<uint64_t>(GmRead(countPtr)) + 1U;
    const uint64_t countOffset = RelayFlagOffset(serverId_, capacity);
    GmWrite(reinterpret_cast<__gm__ uint64_t*>(peermem.sourceReady.get_ptr(commBuffer) + countOffset), encodedCount);
    GmWrite(reinterpret_cast<__gm__ uint64_t*>(peermem.dispatchFlag.get_ptr(commBuffer) + countOffset), encodedCount);
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline uint64_t MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::DispatchBulkReadyFlagOffset(
    uint32_t sourceServer) const
{
    const uint32_t readySlot =
        IsCombineServerDedupEnabled() ? static_cast<uint32_t>(params_.tilingData->compute.numMaxTokensPerRank) : 0U;
    return RelayFlagOffset(sourceServer, readySlot);
}

/*
 * 准备目标 Server 独立的 GM 通知源；普通模式写入 1，Server Combine 模式写入有效数量加 1。
 * 通知 DMA 读取期间不再改写该地址。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline GM_ADDR MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareDispatchReadySource(
    uint32_t targetServer)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    const auto& peermem = params_.communication.layout;
    const auto& commBuffer = params_.communication.base;
    GM_ADDR queueHeader = workspace.urma.relaySendQueue.get_ptr(buffer) + DispatchRelayQueueServerOffset(targetServer);
    GM_ADDR readySource = queueHeader;
    if (IsCombineServerDedupEnabled()) {
        // Combine 仍按有效路由 token 数建表，不能把全量 m_ 或布尔 1 作为尾部 count。
        const uint64_t encodedCount =
            static_cast<uint64_t>(GmRead(reinterpret_cast<__gm__ int32_t*>(queueHeader))) + 1U;
        readySource = peermem.sourceReady.get_ptr(commBuffer) + DispatchBulkReadyFlagOffset(targetServer);
        GmWrite(reinterpret_cast<__gm__ uint64_t*>(readySource), encodedCount);
    } else {
        // 普通模式不再构造队列，复用每个目标独立的 32B header 保存稳定通知源。
        GmWrite(reinterpret_cast<__gm__ uint64_t*>(readySource), uint64_t(1));
    }
    // 通知 DMA 直接读 GM；在途期间 sourceReady 尾槽和普通模式 header 都不再改写。
    GmDataBarrier();
    return readySource;
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline TransferRegion MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::GetDispatchTokenTransfer(
    uint32_t relayRank)
{
    const auto& peermem = params_.communication.layout;
    const uint64_t offset = peermem.dispatchReceive.offsetBytes + RelayTokenOffset(serverId_, 0U);
    return {GetRankWinAddrWithOffset(relayRank, offset), GetRankWinAddrWithOffset(rankId_, offset),
            static_cast<uint64_t>(m_) * relayRecordBytes_};
}

// 同一中继的 token 和可选去重位图共用数据批，尾批在发布 ready 前提交。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::SubmitDispatchTransfers(BatchHandle& batch,
                                                                                               TransferRegion tokens,
                                                                                               TransferRegion bitmap)
{
    auto write = [&](GM_ADDR dst, GM_ADDR src, uint32_t bytes) __attribute__((cce_aicore))
    {
        comm_.WriteRelaxedNbi(batch, dst, src, bytes);
    };
    uint32_t pending = 0U;
    AppendBatchTransfer(comm_, batch, tokens, pending, write);
    AppendBatchTransfer(comm_, batch, bitmap, pending, write);
    if (pending != 0U) {
        comm_.BatchCommit(batch);
    }
}

/*
 * 一级 Dispatch：向单个远端 Server 的同卡号中继发送全量记录和可选 Combine 位图。
 * 最后提交来源就绪通知，整批完成等待留给后续依赖或出口。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::SendDispatchToRemoteServer(uint32_t targetServer,
                                                                                                  uint32_t relayRank)
{
    const auto& peermem = params_.communication.layout;
    GM_ADDR readySource = PrepareDispatchReadySource(targetServer);
    TransferRegion tokens{};
#if defined(MEGA_MOE_ARCH35_DEVICE)
    // token 已提前发送，等待中继本轮清零完成后再写就绪标志。
    GM_ADDR relayEpoch = peermem.rankSync.get_ptr(params_.communication.base) + relayRank * PEERMEM_SYNC_SLOT_SIZE +
                         LAYERED_ROUTE_INDEX_EPOCH_OFFSET;
    WaitUntilGmFlagEquals(reinterpret_cast<__gm__ uint32_t*>(relayEpoch), roundEpoch_);
#else
    tokens = GetDispatchTokenTransfer(relayRank);
#endif
    TransferRegion bitmap{};
    if (IsCombineServerDedupEnabled()) {
        const uint64_t capacity = params_.tilingData->compute.numMaxTokensPerRank;
        bitmap = {
            GetRankWinAddrWithOffset(relayRank, peermem.dispatchFlag.offsetBytes) + RelayFlagOffset(serverId_, 0U),
            peermem.sourceReady.get_ptr(params_.communication.base) + RelayFlagOffset(targetServer, 0U),
            capacity * sizeof(uint64_t)};
    }
    auto batch = comm_.MakeBatchHandle(comm_.GetChannel(relayRank), GetRankWinAddrWithOffset(relayRank, 0));
    if (tokens.bytes != 0U || bitmap.bytes != 0U) {
        SubmitDispatchTransfers(batch, tokens, bitmap);
    }
    GM_ADDR readyTarget =
        GetRankWinAddrWithOffset(relayRank, peermem.dispatchFlag.offsetBytes) + DispatchBulkReadyFlagOffset(serverId_);
    // ready 在同一发送队列排在数据之后，尾写生成 CQE。
    comm_.WriteStrongNbiWithCqe(batch, readyTarget, readySource, sizeof(uint64_t));
    comm_.BatchCommit(batch);
}

/*
 * 一级 Dispatch 入口：由固定归属核向其负责的远端 Server 提交整批发送。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::StartInterServerDispatch()
{
    if (IsCombineServerDedupEnabled() && IsChannelOwner(rankId_)) {
        PublishLocalDispatchRelayCount();
    }
    for (uint32_t targetServer = 0U; targetServer < serverNum_; ++targetServer) {
        const uint32_t relayRank = targetServer * rankNumPerServer_ + rankIdInServer_;
        if (targetServer == serverId_ || relayRank >= worldSize_ || !IsChannelOwner(relayRank)) {
            continue;
        }
        SendDispatchToRemoteServer(targetServer, relayRank);
    }
}

/*
 * 等待远端 Server 的整批数据到达指定 relay，并缓存确认结果；调用方只传入远端来源。
 */
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::EnsureDispatchSourceReady(uint32_t relayRank,
                                                                                                 uint32_t srcServer)
{
    const uint32_t srcRankInServer = relayRank % rankNumPerServer_;
    const uint32_t srcRank = srcServer * rankNumPerServer_ + srcRankInServer;
    // 每个 uint32_t 缓存 32 个来源 rank；商确定字下标，余数确定该字内的 bit。
    const uint32_t cacheWord = srcRank / 32U;
    const uint32_t cacheBit = uint32_t(1) << (srcRank % 32U);
    // bit 为 1 表示已确认该来源整批到达；为 0 仅表示尚未确认。
    const uint32_t readySources = dispatchSourceReadyBitsUb_[cacheWord];
    if ((readySources & cacheBit) != 0U) {
        return;
    }

    const auto& peermem = params_.communication.layout;
    const uint64_t readyOffset = DispatchBulkReadyFlagOffset(srcServer);
    GM_ADDR readyAddr = GetRankWinAddrWithOffset(relayRank, peermem.dispatchFlag.offsetBytes) + readyOffset;
    if (relayRank == rankId_) {
        WaitUntilGmFlagIsNonZero(reinterpret_cast<__gm__ uint64_t*>(readyAddr));
    } else {
        const auto& workspace = params_.workspace.layout;
        const auto& buffer = params_.workspace.base;
        GM_ADDR snapshotAddr = workspace.urma.remoteReadySnapshot.get_ptr(buffer) +
                               static_cast<uint64_t>(blockIdx_) * dispatchRelayFlagSnapshotBytesPerBlock_;
        Channel channel = comm_.GetChannel(relayRank);
        // 只使用独立 GM 快照，不覆盖尚待消费的 Gather 结果或批次 metadata。
        // Drain 确认本次 DMA 已完成；GmRead 绕过 Scalar DCache 读取最新标志。
        while (true) {
            comm_.ReadNbi(channel, snapshotAddr, readyAddr, sizeof(uint64_t));
            comm_.Drain(channel);
            if (GmRead(reinterpret_cast<__gm__ uint64_t*>(snapshotAddr)) != 0U) {
                break;
            }
            BackoffBeforeGmPollRetry();
        }
    }
    // 仅在等待成功后置位，后续专家和 wave 复用确认结果。
    dispatchSourceReadyBitsUb_[cacheWord] = readySources | cacheBit;
}

// 从各源卡槽头加载计数并写回前缀和，完成后发布本 block 的整表就绪标志。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ExportExpertTokenCountTable()
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    auto* countGm =
        reinterpret_cast<__gm__ int32_t*>(params_.communication.layout.maskRecv.get_ptr(params_.communication.base));
    // 槽按本卡专家、源卡顺序排列，与前缀和表一致。
    PipeFence<PIPE_V, PIPE_MTE2, SYNC_EVENT_ID2>();
    CopyGmToUb(cumsumInfoTensor_, countGm,
               CopyRows{static_cast<uint16_t>(worldSize_ * moeExpertPerRank_), sizeof(int32_t), routeIndexSlotBytes_,
                        sizeof(int32_t)},
               GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
    PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID2>();
    // 复用 MTE 的 count 表计算：前缀和 + 专家差分 + maxOutputSize clamp。
#if defined(MEGA_MOE_ARCH35_DEVICE)
    const bool exportRawCounts = blockIdx_ == 0U;
#else
    constexpr bool exportRawCounts = false;
#endif
    // raw count 导出后，wave 元数据可复用这段 UB。
    auto* rawCounts = reinterpret_cast<__ubuf__ int32_t*>(ubBufferUsedAddr_);
    constexpr int32_t LAYERED_COUNT_MASK = -1; // Layered 槽保存无标记的 int32 计数。
    if (exportRawCounts) {
        ComputeExpertCountTablesVF<LAYERED_COUNT_MASK, true>(cumsumInfoTensor_, expertTokenNumsOutTensor_,
                                                             moeExpertPerRank_, worldSize_, maxOutputSize_, rawCounts);
    } else {
        ComputeExpertCountTablesVF<LAYERED_COUNT_MASK>(cumsumInfoTensor_, expertTokenNumsOutTensor_, moeExpertPerRank_,
                                                       worldSize_, maxOutputSize_);
    }

    const BlockWorkspaceContext countWorkspace{blockIdx_, aicNum_};
    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, moeExpertPerRank_, 0U, true);
    PipeFence<PIPE_V, PIPE_MTE3, SYNC_EVENT_ID2>();
    CopyUbToGm(expertRecvCountsGm_ + countOffset, expertTokenNumsOutTensor_,
               moeExpertPerRank_ * static_cast<uint32_t>(sizeof(int32_t)));
    CopyUbToGm(cumsumGm_, cumsumInfoTensor_, worldSize_ * moeExpertPerRank_ * static_cast<uint32_t>(sizeof(int32_t)));
    if (exportRawCounts) {
        CopyUbToGm(expertTokenNumsOut_, rawCounts, moeExpertPerRank_ * static_cast<uint32_t>(sizeof(int32_t)));
    }
    // 先等计数写回，再发布就绪并复用元数据区。
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID2>();

    __gm__ int32_t* tokenCountReadyFlag =
        reinterpret_cast<__gm__ int32_t*>(workspace.sync.countsReady.get_ptr(buffer)) +
        static_cast<uint64_t>(blockIdx_) * INT_CACHELINE;
    GmWrite(tokenCountReadyFlag, static_cast<int32_t>(1));
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::PrepareExpertTokenCountTable()
{
    ExportExpertTokenCountTable();
    // 缓存仅由本核 AIV1 消费，先发布整表就绪，再用 VF 完成元数据统计，避免延后其他角色读取计数。
    // VF 复用 metadata 区前缀：result[0] 为 totalMGroups，result[8] 为最后非空专家下标。
    auto* waveMetaTensor = reinterpret_cast<__ubuf__ int32_t*>(ubBufferUsedAddr_);
    ComputeLayeredWaveMetaVF(expertTokenNumsOutTensor_, waveMetaTensor, moeExpertPerRank_);
    PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();

    const uint64_t totalGroups = static_cast<uint64_t>(waveMetaTensor[0]);
    const uint64_t groupsPerWave = mGroupsPerWave_;
    const bool hasTrailingEmptyExperts = waveMetaTensor[8] < static_cast<int32_t>(moeExpertPerRank_ - 1U);
    gmmWaveCount_ = Ops::Base::CeilDiv(totalGroups, groupsPerWave);
    // 未满的末 wave 可以遍历尾部空专家。恰好满载或全空时，为它们单独保留一个 wave。
    if (hasTrailingEmptyExperts && totalGroups % groupsPerWave == 0U) {
        ++gmmWaveCount_;
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::UpdateLocalRelayWeight(
    int32_t copyIdx, __ubuf__ const uint8_t* copySlot, TEventID eventId)
{
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    if (TopkWeightsPrefetch) {
        PipeWait<PIPE_MTE2, PIPE_S>(eventId);
        const uint32_t weightOffsetInUb = mxQuantTokenAlignBytes_ + mxQuantScaleAlignBytes_;
        __ubuf__ const int32_t* weights = reinterpret_cast<__ubuf__ const int32_t*>(copySlot + weightOffsetInUb);
        int32_t topkIndex =
            static_cast<uint32_t>(metaInfoTensor_[copyIdx * INT32_PER_256B + LAYERED_ROUTE_INDEX]) % topK_;
        int32_t weightBits = weights[static_cast<uint32_t>(topkIndex)];
        (metaInfoTensor_ + (copyIdx * INT32_PER_256B))[WEIGHT_INDEX] = weightBits;
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::LoadLocalRelayToken(
    uint32_t srcServer, uint32_t tokenIndex, __ubuf__ uint8_t* copySlot, uint32_t copyBytes, TEventID eventId)
{
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    PipeWait<PIPE_MTE3, PIPE_MTE2>(eventId);
    const auto& peermem = params_.communication.layout;
    GM_ADDR src = GetRankWinAddrWithOffset(rankId_, peermem.dispatchReceive.offsetBytes) +
                  RelayTokenOffset(srcServer, tokenIndex);
    CopyGmToUb(copySlot, src, copyBytes);
    PipeNotify<PIPE_MTE2, PIPE_MTE3>(eventId);
    if (TopkWeightsPrefetch) {
        PipeNotify<PIPE_MTE2, PIPE_S>(eventId);
    }
}

// ============================================================================
// CopyTokensFromLocalRelay：本卡中转使用 UB 多 buffer 搬运 token 与 scale
// ----------------------------------------------------------------------------
//   prime: 发出前 DISPATCH_COPY_BUFFER_COUNT 个 token 的 MTE2。
//   steady: 每轮执行 MTE3_out[i] + MTE2_in[i + DISPATCH_COPY_BUFFER_COUNT]，循环复用槽位。
//   drain: 收尾不再发新 MTE2，只等待 MTE3 完成。
// ============================================================================
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CopyTokensFromLocalRelay(
    int32_t rowDstOffsetInCore, uint32_t srcServer, int32_t copyNum, uint32_t copyBytes)
{
    constexpr TEventID kBufEvents[DISPATCH_COPY_BUFFER_COUNT] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
    for (int32_t bufferIdx = 0; bufferIdx < DISPATCH_COPY_BUFFER_COUNT; ++bufferIdx) {
        PipeNotify<PIPE_MTE3, PIPE_MTE2>(kBufEvents[bufferIdx]);
    }

    int32_t primeCount = copyNum < DISPATCH_COPY_BUFFER_COUNT ? copyNum : DISPATCH_COPY_BUFFER_COUNT;
    for (int32_t primeIdx = 0; primeIdx < primeCount; ++primeIdx) {
        int32_t tokenIndex =
            static_cast<uint32_t>(metaInfoTensor_[primeIdx * INT32_PER_256B + LAYERED_ROUTE_INDEX]) / topK_;
        TEventID eventId = kBufEvents[primeIdx];
        __ubuf__ uint8_t* copySlot = copyBufferBase_ + primeIdx * mxQuantTokenScaleAlignBytes_;
        LoadLocalRelayToken(srcServer, static_cast<uint32_t>(tokenIndex), copySlot, copyBytes, eventId);
    }

    GM_ADDR records = params_.workspace.layout.urma.dispatchRecords.get_ptr(params_.workspace.base);
    for (int32_t copyIdx = 0; copyIdx < copyNum; ++copyIdx) {
        int32_t outIdx = copyIdx % DISPATCH_COPY_BUFFER_COUNT;
        TEventID eventId = kBufEvents[outIdx];
        PipeWait<PIPE_MTE2, PIPE_MTE3>(eventId);

        __ubuf__ uint8_t* copySlot = copyBufferBase_ + outIdx * mxQuantTokenScaleAlignBytes_;
        UpdateLocalRelayWeight(copyIdx, copySlot, eventId);
        const uint64_t row = static_cast<uint64_t>(rowDstOffsetInCore) + copyIdx;
        CopyUbToGm(records + row * relayRecordBytes_, copySlot, copyBytes);
        PipeNotify<PIPE_MTE3, PIPE_MTE2>(eventId);

        int32_t nextIdx = copyIdx + DISPATCH_COPY_BUFFER_COUNT;
        if (nextIdx < copyNum) {
            int32_t tokenIndex =
                static_cast<uint32_t>(metaInfoTensor_[nextIdx * INT32_PER_256B + LAYERED_ROUTE_INDEX]) / topK_;
            // 等待本轮 MTE3 完成后再复用 outIdx 槽。
            LoadLocalRelayToken(srcServer, static_cast<uint32_t>(tokenIndex), copySlot, copyBytes, eventId);
        }
    }

    for (int32_t bufferIdx = 0; bufferIdx < DISPATCH_COPY_BUFFER_COUNT; ++bufferIdx) {
        PipeWait<PIPE_MTE3, PIPE_MTE2>(kBufEvents[bufferIdx]);
    }
}

// TopK 权重预取开启时，按路由的 topK 槽将已读回的权重填入 metadata。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::UpdateRemoteDispatchWeights(
    const WorkRange& rows)
{
    const auto& workspace = params_.workspace.layout;
    const auto& buffer = params_.workspace.base;
    GM_ADDR weightsBase =
        workspace.urma.dispatchRecords.get_ptr(buffer) + mxQuantTokenAlignBytes_ + mxQuantScaleAlignBytes_;
    for (uint32_t index = 0; index < rows.count; ++index) {
        auto* record = metaInfoTensor_ + index * INT32_PER_256B;
        if (static_cast<uint32_t>(record[RANK_ID]) % rankNumPerServer_ == rankIdInServer_) {
            continue; // 本地中继搬出 metadata 前已回填权重。
        }
        const uint64_t dstRow = static_cast<uint64_t>(rows.start) + index;
        uint32_t topkIndex = static_cast<uint32_t>(record[LAYERED_ROUTE_INDEX]) % topK_;
        auto* weights = reinterpret_cast<__gm__ int32_t*>(weightsBase + dstRow * relayRecordBytes_);
        record[WEIGHT_INDEX] = GmRead(weights + topkIndex);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
template <typename IndexType>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CopyLocalDispatchTokens(
    int32_t dstRow, int32_t srcRank, int32_t tokenCount, __ubuf__ IndexType* indices)
{
    const bool TopkWeightsPrefetch = params_.tilingData->isTopkWeightsPrefetch;
    if (tokenCount <= 0) {
        return;
    }
    uint32_t copyBytes = mxQuantTokenScaleAlignBytes_;
    if (!TopkWeightsPrefetch) {
        // mode4 一级记录仍保留中继归约所需权重，二级只搬 token 和 scale。
        copyBytes =
            Ops::Base::CeilAlign(mxQuantTokenAlignBytes_ + mxQuantScaleAlignBytes_, static_cast<uint32_t>(ALIGN_32));
    }
    uint32_t srcServer = static_cast<uint32_t>(srcRank) / rankNumPerServer_;

    for (int32_t i = 0; i < tokenCount; ++i) {
        int32_t topkIndex = indices[i];
        auto* record = metaInfoTensor_ + i * INT32_PER_256B;
        record[RANK_ID] = srcRank;
        record[LAYERED_ROUTE_INDEX] = topkIndex;
    }

    CopyTokensFromLocalRelay(dstRow, srcServer, tokenCount, copyBytes);
    PipeFence<PIPE_S, PIPE_MTE3, SYNC_EVENT_ID3>();
    CopyUbToGm((metadataGm_ + static_cast<uint64_t>(dstRow) * INT32_PER_256B), metaInfoTensor_,
               (tokenCount * INT32_PER_256B) * sizeof(int32_t));
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID3>();
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline __ubuf__ uint8_t* MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::LoadDispatchGroupIndices(
    uint32_t expert, uint32_t srcRank, uint32_t start, uint32_t count)
{
    const uint64_t slot = static_cast<uint64_t>(expert) * worldSize_ + srcRank;
    GM_ADDR indicesGm = params_.communication.layout.maskRecv.get_ptr(params_.communication.base) +
                        slot * routeIndexSlotBytes_ + LAYERED_ROUTE_COUNT_HEADER_BYTES;
    auto* indices = reinterpret_cast<__ubuf__ uint8_t*>(ALIGN_512);
    PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID4>();
    CopyGmToUb(indices, indicesGm + static_cast<uint64_t>(start) * routeIndexTypeBytes_, count * routeIndexTypeBytes_);
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>();
    return indices;
}

// 每个来源的目标行连续。metadata 须先写回，完成核可能与提交核使用不同的 UB。
template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReadRemoteDispatchSource(
    uint32_t expert, uint32_t srcRank, const WorkRange& rows, uint32_t indexStart, GM_ADDR relayRecords,
    BatchHandle& batch)
{
    const TopkIndexUbView route{LoadDispatchGroupIndices(expert, srcRank, indexStart, rows.count),
                                routeIndexTypeBytes_};
    GM_ADDR records = params_.workspace.layout.urma.dispatchRecords.get_ptr(params_.workspace.base) +
                      static_cast<uint64_t>(rows.start) * relayRecordBytes_;
    const uint32_t readBytes = mxQuantTokenAlignBytes_ + mxQuantScaleAlignBytes_ +
                               (params_.tilingData->isTopkWeightsPrefetch ? weightAlignBytes_ : 0U);
    const uint32_t server = srcRank / rankNumPerServer_;
    for (uint32_t index = 0; index < rows.count; ++index) {
        const int32_t topkIndex = route.Read(index);
        __ubuf__ int32_t* record = metaInfoTensor_ + index * INT32_PER_256B;
        record[RANK_ID] = static_cast<int32_t>(srcRank);
        record[LAYERED_ROUTE_INDEX] = topkIndex;
        GM_ADDR source = relayRecords + RelayTokenOffset(server, static_cast<uint32_t>(topkIndex) / topK_);
        comm_.ReadRelaxedNbi(batch, records + static_cast<uint64_t>(index) * relayRecordBytes_, source, readBytes);
    }
    PipeFence<PIPE_S, PIPE_MTE3, SYNC_EVENT_ID3>();
    CopyUbToGm(metadataGm_ + static_cast<uint64_t>(rows.start) * INT32_PER_256B, metaInfoTensor_,
               rows.count * INT32_PER_256B * sizeof(int32_t));
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID3>();
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CopyLocalDispatchGroup(uint32_t expert,
                                                                                              const WorkRange& rows,
                                                                                              uint32_t firstRank,
                                                                                              uint32_t endRank)
{
    for (uint32_t rank = firstRank; rank < endRank; rank += rankNumPerServer_) {
        const uint32_t slot = expert * worldSize_ + rank;
        const uint32_t begin = slot == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[slot - 1U]);
        const uint32_t end = static_cast<uint32_t>(cumsumInfoTensor_[slot]);
        const WorkRange sourceRows = IntersectWorkRanges(rows, {begin, end - begin});
        if (sourceRows.count == 0U) {
            continue;
        }
        const uint32_t server = rank / rankNumPerServer_;
        if (server != serverId_) {
            EnsureDispatchSourceReady(rankId_, server);
        }
        __ubuf__ uint8_t* indices = LoadDispatchGroupIndices(expert, rank, sourceRows.start - begin, sourceRows.count);
        if (routeIndexTypeBytes_ == sizeof(int16_t)) {
            CopyLocalDispatchTokens(sourceRows.start, rank, sourceRows.count,
                                    reinterpret_cast<__ubuf__ int16_t*>(indices));
        } else {
            CopyLocalDispatchTokens(sourceRows.start, rank, sourceRows.count,
                                    reinterpret_cast<__ubuf__ int32_t*>(indices));
        }
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReadRemoteDispatchGroup(
    uint32_t expert, const WorkRange& rows, const WorkRange& ranks, uint32_t firstRank, uint32_t relayRank,
    __gm__ uint32_t* flag)
{
    const uint32_t endRank = ranks.start + ranks.count;
    bool hasRows = false;
    /*
     * 首尾源卡一定有贡献，中间可能有空卡。
     * ready 探测和数据批读共用 SQ，探测须在建批前完成。
     */
    for (uint32_t rank = firstRank; rank < endRank; rank += rankNumPerServer_) {
        const uint32_t slot = expert * worldSize_ + rank;
        if (rank != ranks.start && rank != endRank - 1U && cumsumInfoTensor_[slot] == cumsumInfoTensor_[slot - 1U]) {
            continue;
        }
        hasRows = true;
        const uint32_t server = rank / rankNumPerServer_;
        if (server != serverId_) {
            EnsureDispatchSourceReady(relayRank, server);
        }
    }
    if (hasRows) {
        const auto& peermem = params_.communication.layout;
        GM_ADDR relayWindow = GetRankWinAddrWithOffset(relayRank, 0U);
        GM_ADDR relayRecords = relayWindow + peermem.dispatchReceive.offsetBytes;
        auto batch = comm_.MakeBatchHandle(comm_.GetChannel(relayRank), relayWindow);
        for (uint32_t rank = firstRank; rank < endRank; rank += rankNumPerServer_) {
            const uint32_t slot = expert * worldSize_ + rank;
            const uint32_t begin = slot == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[slot - 1U]);
            const uint32_t end = static_cast<uint32_t>(cumsumInfoTensor_[slot]);
            const WorkRange sourceRows = IntersectWorkRanges(rows, {begin, end - begin});
            if (sourceRows.count != 0U) {
                ReadRemoteDispatchSource(expert, rank, sourceRows, sourceRows.start - begin, relayRecords, batch);
            }
        }
        GM_ADDR epoch = relayWindow + peermem.rankSync.offsetBytes +
                        static_cast<uint64_t>(rankId_) * PEERMEM_SYNC_SLOT_SIZE + DISPATCH_READ_EPOCH_OFFSET;
        comm_.ReadStrongNbiWithCqe(batch, reinterpret_cast<GM_ADDR>(flag), epoch, sizeof(uint32_t));
        comm_.BatchCommit(batch);
    } else {
        // 该中继没有本组的数据行，提交核直接写本地完成槽。
        GmWrite(flag, roundEpoch_);
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::SubmitDispatchRecordGroup(
    uint32_t expert, const WorkRange& rows, const WorkRange& ranks, uint32_t relativeBlock, __gm__ uint32_t* flags)
{
    const uint32_t endRank = ranks.start + ranks.count;
    const uint32_t firstServerRank = ranks.start - ranks.start % rankNumPerServer_;
    for (uint32_t relay = relativeBlock; relay < rankNumPerServer_; relay += blockNum_) {
        uint32_t firstRank = firstServerRank + relay;
        if (firstRank < ranks.start) {
            firstRank += rankNumPerServer_;
        }
        __gm__ uint32_t* flag = flags + relay * INT_CACHELINE;
        if (relay == rankIdInServer_) {
            CopyLocalDispatchGroup(expert, rows, firstRank, endRank);
            GmWrite(flag, roundEpoch_);
        } else {
            const uint32_t relayRank = serverId_ * rankNumPerServer_ + relay;
            ReadRemoteDispatchGroup(expert, rows, ranks, firstRank, relayRank, flag);
        }
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::SubmitDispatchWaveGroups(
    const WorkRange& experts, const WorkRange& waveRows, uint32_t groupIndex, uint32_t relativeBlock,
    __gm__ uint32_t* epochs)
{
    const uint32_t firstSlot = experts.start * worldSize_;
    uint32_t expertBegin = firstSlot == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[firstSlot - 1U]);
    const uint64_t groupStride = static_cast<uint64_t>(rankNumPerServer_) * INT_CACHELINE;
    for (uint32_t expert = experts.start; expert < experts.start + experts.count; ++expert) {
        __ubuf__ const int32_t* ends = cumsumInfoTensor_ + expert * worldSize_;
        const uint32_t expertEnd = static_cast<uint32_t>(ends[worldSize_ - 1U]);
        const WorkRange rows = IntersectWorkRanges(waveRows, {expertBegin, expertEnd - expertBegin});
        uint32_t rank = 0U;
        uint32_t rankEnd = static_cast<uint32_t>(ends[rank]);
        for (uint32_t offset = 0; offset < rows.count; offset += L1_TILE_M_256, ++groupIndex) {
            const uint32_t remaining = rows.count - offset;
            const WorkRange group{rows.start + offset, remaining < L1_TILE_M_256 ? remaining : L1_TILE_M_256};
            // 前缀和按来源 rank 排列，上一组的末张源卡可能继续贡献下一组。
            while (rankEnd <= group.start) {
                rankEnd = static_cast<uint32_t>(ends[++rank]);
            }
            const uint32_t firstRank = rank;
            while (rankEnd < group.start + group.count) {
                rankEnd = static_cast<uint32_t>(ends[++rank]);
            }
            SubmitDispatchRecordGroup(expert, group, {firstRank, rank - firstRank + 1U}, relativeBlock,
                                      epochs + groupIndex * groupStride);
        }
        expertBegin = expertEnd;
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CompleteDispatchRecordGroup(
    const WorkRange& rows, __gm__ uint32_t* flags, __gm__ int32_t* ready)
{
    WaitForDispatchReadEpochs(flags);
    if (params_.tilingData->isTopkWeightsPrefetch) {
        __gm__ int32_t* metadata = metadataGm_ + static_cast<uint64_t>(rows.start) * INT32_PER_256B;
        const uint32_t bytes = rows.count * INT32_PER_256B * sizeof(int32_t);
        CopyGmToUb(metaInfoTensor_, metadata, bytes, GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
        PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID3>();
        UpdateRemoteDispatchWeights(rows);
        PipeFence<PIPE_S, PIPE_MTE3, SYNC_EVENT_ID3>();
        CopyUbToGm(metadata, metaInfoTensor_, bytes);
        PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID3>();
    }
    atomicAdd(ready, static_cast<int32_t>(rows.count));
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::CompleteDispatchWaveGroups(
    const WorkRange& experts, const WorkRange& waveRows, uint32_t groupIndex, const AivJobContext& job,
    __gm__ uint32_t* epochs)
{
    const uint32_t firstSlot = experts.start * worldSize_;
    uint32_t expertBegin = firstSlot == 0U ? 0U : static_cast<uint32_t>(cumsumInfoTensor_[firstSlot - 1U]);
    __gm__ int32_t* ready =
        params_.workspace.layout.sync.dispatchReady.template get_ptr<int32_t>(params_.workspace.base);
    const uint64_t groupStride = static_cast<uint64_t>(rankNumPerServer_) * INT_CACHELINE;
    // 全局组号决定确认核，跨专家或跨 wave 时继续同一次轮转。
    uint32_t nextGroup = groupIndex + (job.jobIndex + job.totalJobs - groupIndex % job.totalJobs) % job.totalJobs;
    for (uint32_t expert = experts.start; expert < experts.start + experts.count; ++expert) {
        const uint32_t expertEnd = static_cast<uint32_t>(cumsumInfoTensor_[(expert + 1U) * worldSize_ - 1U]);
        const WorkRange rows = IntersectWorkRanges(waveRows, {expertBegin, expertEnd - expertBegin});
        const uint32_t endGroup = groupIndex + Ops::Base::CeilDiv(rows.count, static_cast<uint32_t>(L1_TILE_M_256));
        const uint32_t expertGroup = (rows.start - expertBegin) / L1_TILE_M_256;
        __gm__ int32_t* expertReady = ready + static_cast<uint64_t>(expert) * dispatchFlagSlotsPerExpert_;
        for (; nextGroup < endGroup; nextGroup += job.totalJobs) {
            const uint32_t groupOffset = nextGroup - groupIndex;
            const uint32_t offset = groupOffset * L1_TILE_M_256;
            const uint32_t remaining = rows.count - offset;
            const WorkRange group{rows.start + offset, remaining < L1_TILE_M_256 ? remaining : L1_TILE_M_256};
            CompleteDispatchRecordGroup(group, epochs + nextGroup * groupStride,
                                        expertReady + (expertGroup + groupOffset) * INT_CACHELINE);
        }
        groupIndex = endGroup;
        expertBegin = expertEnd;
    }
}

template <TemplateMegaMoeLayeredTypeClass>
__aicore__ inline void MegaMoeLayered<TemplateMegaMoeLayeredTypeFunc>::ReceiveDispatchTokenRange(
    const ExpertTokenRange& range)
{
    if (range.begin.globalTokenIndex >= range.end.globalTokenIndex || range.begin.globalTokenIndex >= maxOutputSize_) {
        return;
    }
    CopyGmToUb(cumsumInfoTensor_, cumsumGm_, static_cast<uint32_t>(worldSize_ * moeExpertPerRank_ * sizeof(int32_t)),
               GmLoadCacheMode::NORMAL_FIRST_VICTIM, true);
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID2>();
    metaInfoTensor_ = reinterpret_cast<__ubuf__ int32_t*>(ubBufferUsedAddr_);
    const uint32_t firstOwner = GetChannelOwnerBlock(serverId_ * rankNumPerServer_);
    const uint32_t relativeBlock = (blockIdx_ + blockNum_ - firstOwner) % blockNum_;
    __gm__ uint32_t* epochs =
        params_.workspace.layout.urma.dispatchReadEpochs.template get_ptr<uint32_t>(params_.workspace.base);
    const uint64_t endRow = range.end.globalTokenIndex < maxOutputSize_ ? range.end.globalTokenIndex : maxOutputSize_;
    const WorkRange waveRows{static_cast<uint32_t>(range.begin.globalTokenIndex),
                             static_cast<uint32_t>(endRow - range.begin.globalTokenIndex)};
    const uint32_t endExpert = range.end.expertIdx + (range.end.tokenIndexInExpert != 0U ? 1U : 0U);
    const WorkRange experts{range.begin.expertIdx, endExpert - range.begin.expertIdx};
    const uint32_t groupIndex = static_cast<uint32_t>(range.begin.paddedTokenIndex / L1_TILE_M_256);
    if (relativeBlock < rankNumPerServer_) {
        SubmitDispatchWaveGroups(experts, waveRows, groupIndex, relativeBlock, epochs);
    }
    if (blockNum_ <= rankNumPerServer_) {
        // 每核都有中继要提交，发完本 wave 后全部核分组确认。
        CompleteDispatchWaveGroups(experts, waveRows, groupIndex, {relativeBlock, blockNum_}, epochs);
    } else if (relativeBlock >= rankNumPerServer_) {
        // 有多余通信核时，只由这些核分组确认，提交核可以继续发请求。
        const AivJobContext helpers{relativeBlock - rankNumPerServer_, blockNum_ - rankNumPerServer_};
        CompleteDispatchWaveGroups(experts, waveRows, groupIndex, helpers, epochs);
    }
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_LAYERED_DISPATCH_H
