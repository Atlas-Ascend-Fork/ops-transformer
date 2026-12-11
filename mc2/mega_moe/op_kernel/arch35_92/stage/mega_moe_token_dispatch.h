/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_TOKEN_DISPATCH_H
#define MEGA_MOE_TOKEN_DISPATCH_H

#include "../common/mega_moe_sync.h"
#include "mega_moe_expert_count.h"
#include "../common/mega_moe_utils.h"
#include "../common/mega_moe_copy.h"
#include "mega_moe_token_quant.h"
#include "../mega_moe_vf/mega_moe_dispatch_phase_vf.h"
#include "mega_moe_token_dedup.h"

namespace MegaMoeImpl {

using namespace AscendC;

// Token Dispatch 的阶段私有配置。任务分工(BlockJobContext)与 count 槽位(BlockWorkspaceContext)
// 与 GMM 阶段共用编排层的同一份实例，不在此重复持有。
struct TokenDispatchConfig {
    uint64_t maxOutputSize;
    MegaMoeDispatchBufferConfig bufferConfig;
    uint64_t routeIndexAlignSize;
    uint64_t quantWinOffset;
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    DedupConfig dedup; // dedupMode==0 时所有去重字段为空，走基线路径
    DispatchRowOrder rowOrder;
    uint32_t sourceRotation; // 按逻辑 Block 轮转读源起点，不改变目标行序。
    bool writeBatch = false; // Arch35 A4W4 普通路径使用 16 行双缓冲。
};

template <typename ActivationType>
struct TokenDispatchScratch {
    __gm__ int32_t* expertRecvCountsGm = nullptr;
    __gm__ int32_t* cumsumGm = nullptr;
    TopkIndexUbView validTopkIndexTensor;
    __ubuf__ int32_t* cumsumInfoTensor = nullptr;
    uint32_t copyTmpBaseAddr;
    __ubuf__ int32_t* metaInfoTensor = nullptr;
    __ubuf__ int32_t* expertTokenNumsOutTensor = nullptr;
    int64_t recvTokenDataBytes; // 单个 token 有效数据的字节数，不含 scale、路由权重及填充。
    int64_t revScaleElemCnt;
    // 去重暂存区动态基址：紧跟 dispatch 固定 UB 区尾（host 已按 DEDUP_DISPATCH_UB_RESERVE_BYTES 预留）。
    uint32_t dedupUbBaseAddr = 0U;
};

// 当前物理 AIV1 在单个专家内负责的左闭右开 row 区间。
struct ExpertDispatchCoreRange {
    uint32_t expertGlobalRowBegin;
    uint32_t localExpertRowBegin;
    uint32_t localExpertRowEnd;
    uint64_t paddedExpertRowBegin = 0U;
};

#ifdef MEGA_MOE_ARCH35_DEVICE
// 复用主线来源位图，记录当前分批写回所需的行坐标。
struct DispatchInterleavePhase {
    int32_t rowBegin = 0;
    int32_t ordinalBegin = 0;
    int32_t activeSources;
    uint32_t rankCount;
    uint32_t rotation;
    uint64_t sources;
};

struct DispatchSourceRows {
    int32_t firstRow;
    int32_t begin;
    int32_t end;
};

struct DispatchWriteBatch {
    WorkRange rows;
    uint64_t physicalRow;
    TEventID event;
    bool reuse;
    __ubuf__ uint8_t* records;
    __ubuf__ uint8_t* scales;
    __ubuf__ int32_t* metadata;
};
#endif

// 基线 dispatch 落地目标的 GM 视图集合（按段起始行 rowDstOffset 偏置）。
template <typename ActivationType, typename QuantScaleType>
struct DispatchCopyTargets {
    __gm__ ActivationType* remoteRank = nullptr;
    __gm__ ActivationType* tokenRev = nullptr;
    __gm__ QuantScaleType* scaleRev = nullptr;
    __gm__ int32_t* metaInfo = nullptr;
    __gm__ int32_t* revWeights = nullptr;
};

// 由 tiling/peermem/quant 配置装配 Token Dispatch 阶段配置（普通与 wave 编排模板共用）。
__aicore__ inline TokenDispatchConfig CreateTokenDispatchConfig(const Params& params,
                                                                const QuantProcessConfig& quantProcessConfig)
{
    const auto& peermem = params.communication.layout;
    uint64_t quantWinOffset = static_cast<uint64_t>(peermem.quantTokenScale.offsetBytes);
    return {
        .maxOutputSize = static_cast<uint64_t>(params.tilingData->compute.maxOutputSize),
        .bufferConfig = params.tilingData->dispatchBufferConfig,
        .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData->compute)),
        .quantWinOffset = quantWinOffset,
        .quantTokenAlignBytes = quantProcessConfig.quantTokenAlignBytes,
        .quantScaleAlignBytes = quantProcessConfig.quantScaleAlignBytes,
        .quantTokenScaleAlignBytes = quantProcessConfig.quantTokenScaleAlignBytes,
        .dedup = CreateDedupConfig(params),
        .rowOrder = params.tilingData->dispatchRowOrder,
        .sourceRotation =
            MegaMoeHardwarePolicy::GetAicBlockIdx() % static_cast<uint32_t>(params.tilingData->compute.epWorldSize),
#ifdef MEGA_MOE_ARCH35_DEVICE
        .writeBatch = UseDispatchSourceRowInterleave(params.tilingData->compute),
#endif
    };
}

template <typename ActivationType>
__aicore__ inline __ubuf__ ActivationType* GetDispatchCopyBuffer(const TokenDispatchConfig& context,
                                                                 const TokenDispatchScratch<ActivationType>& scratch,
                                                                 int32_t bufferIdx)
{
    return reinterpret_cast<__ubuf__ ActivationType*>(scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) *
                                                                                    context.quantTokenScaleAlignBytes);
}

// 逐行与分批写回使用相同的 metadata 编码。
__aicore__ inline void StoreDispatchTokenMetadata(__ubuf__ int32_t* metadata, int32_t source, int32_t token,
                                                  int32_t topkIndex, uint32_t topK, bool flatRouteIndex)
{
    metadata[RANK_ID] = source;
    metadata[TOKEN_ID] = token;
    metadata[TOPK_INDEX] = topkIndex - token * static_cast<int32_t>(topK);
    if (flatRouteIndex) {
        metadata[FLAT_ROUTE_INDEX] = topkIndex;
    }
}

template <bool IsBufferReuse, typename ActivationType>
__aicore__ inline void FetchDispatchTokenAndMetaInfo(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                     const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t topkIndex, int32_t remoteRankIdx,
                                                     __gm__ ActivationType* remoteRecordsGm)
{
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    __ubuf__ ActivationType* copyTmpTensor = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    int32_t tokenIndex = topkIndex / static_cast<int32_t>(params.tilingData->compute.topK);
    uint64_t remoteCopyOffset =
        static_cast<uint64_t>(tokenIndex) * static_cast<uint64_t>(context.quantTokenScaleAlignBytes);
    if constexpr (IsBufferReuse) {
        PipeWait<PIPE_MTE3, PIPE_MTE2>(eventId);
    }
    CopyGmToUb(copyTmpTensor, reinterpret_cast<__gm__ uint8_t*>(remoteRecordsGm) + remoteCopyOffset,
               context.quantTokenScaleAlignBytes);
    PipeNotify<PIPE_MTE2, PIPE_MTE3>(eventId);

    if constexpr (IsBufferReuse) {
        PipeWait<PIPE_MTE3, PIPE_S>(eventId);
    }
    StoreDispatchTokenMetadata(scratch.metaInfoTensor + bufferIdx * INT32_PER_256B, remoteRankIdx, tokenIndex,
                               topkIndex, static_cast<uint32_t>(params.tilingData->compute.topK),
                               IsFlatRouteIndexReuseShape(params));
    // 事件分叉与 Store 侧的消费条件同式：记录带权重段（topk 提前乘权或 tkw=0 combine 去重）时
    // Store 要标量读权重，走 MTE2_S；否则直接放行 S_MTE3。
    if (topkWeightsPrefetch || IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
        PipeNotify<PIPE_MTE2, PIPE_S>(eventId);
    } else {
        PipeNotify<PIPE_S, PIPE_MTE3>(eventId);
    }
}

// copyIdx 同时是段内目标行号：三个调用点的 ring 排空顺序保证写出行与匹配序恒一一对应。
template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void StoreDispatchTokenAndMetaInfo(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                     const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     __gm__ ActivationType* recvDataGm,
                                                     __gm__ QuantScaleType* recvScaleGm, __gm__ int32_t* metadataGm,
                                                     __gm__ int32_t* recvWeightsGm, int32_t copyStartIdx,
                                                     int32_t copyIdx, int32_t dstStride = 1)
{
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    PipeWait<PIPE_MTE2, PIPE_MTE3>(eventId);
    __ubuf__ ActivationType* tokenScaleBuffer = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    // void 表示报文没有 scale 段，仅搬运 token 和可选路由权重。
    __ubuf__ QuantScaleType* scaleBuffer = nullptr;
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        scaleBuffer = reinterpret_cast<__ubuf__ QuantScaleType*>(reinterpret_cast<__ubuf__ uint8_t*>(tokenScaleBuffer) +
                                                                 context.quantTokenAlignBytes);
    }
    if (topkWeightsPrefetch || IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
        PipeWait<PIPE_MTE2, PIPE_S>(eventId);
        const uint32_t weightOffsetInElements =
            (context.quantTokenAlignBytes + context.quantScaleAlignBytes) / sizeof(ActivationType);
        auto* weightBitsTensor = reinterpret_cast<__ubuf__ int32_t*>(tokenScaleBuffer + weightOffsetInElements);
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + copyIdx));
        int32_t weightBits =
            weightBitsTensor[static_cast<uint32_t>(topkIndex % static_cast<int32_t>(params.tilingData->compute.topK))];
        scratch.metaInfoTensor[(bufferIdx * INT32_PER_256B) + (WEIGHT_INDEX)] = weightBits;
        PipeNotify<PIPE_S, PIPE_MTE3>(eventId);
        // dc 单开（combine 去重 + dispatch 去重关）时本路径是唯一落地入口：每行把整 token
        // 权重段落到自己的 revWeights 槽，供 merge 在 LAST 行一次连续读回乘权。
        if (!topkWeightsPrefetch) {
            if (IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
                const uint32_t topK = static_cast<uint32_t>(params.tilingData->compute.topK);
                const uint32_t weightAlignInt32 =
                    Ops::Base::CeilAlign(topK * static_cast<uint32_t>(sizeof(float)), static_cast<uint32_t>(ALIGN_32)) /
                    static_cast<uint32_t>(sizeof(int32_t));
                CopyUbToGm((recvWeightsGm +
                            (static_cast<uint64_t>(copyIdx) * static_cast<uint64_t>(dstStride) * weightAlignInt32)),
                           weightBitsTensor, topK * static_cast<uint32_t>(sizeof(float)));
            }
        }
    }
    auto* recvDataBytes = reinterpret_cast<__gm__ uint8_t*>(recvDataGm);
    CopyUbToGm(recvDataBytes + static_cast<int64_t>(copyIdx) * dstStride * scratch.recvTokenDataBytes, tokenScaleBuffer,
               static_cast<uint16_t>(scratch.recvTokenDataBytes));
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        CopyUbToGm((recvScaleGm + (static_cast<int64_t>(copyIdx) * dstStride * scratch.revScaleElemCnt)), scaleBuffer,
                   static_cast<uint16_t>(scratch.revScaleElemCnt * sizeof(QuantScaleType)));
    }
    PipeWait<PIPE_S, PIPE_MTE3>(eventId);
    CopyUbToGm((metadataGm + (static_cast<int64_t>(copyIdx) * dstStride * INT32_PER_256B)),
               (scratch.metaInfoTensor + (bufferIdx * INT32_PER_256B)), (INT32_PER_256B) * sizeof(int32_t));
    PipeNotify<PIPE_MTE3, PIPE_MTE2>(eventId);
    PipeNotify<PIPE_MTE3, PIPE_S>(eventId);
}

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline DispatchCopyTargets<ActivationType, QuantScaleType> CreateDispatchCopyTargets(
    bool topkWeightsPrefetch, const TokenDispatchConfig& context, const Params& params, GM_ADDR* winRankAddr,
    const TokenDispatchScratch<ActivationType>& scratch, int32_t rowDstOffset, int32_t remoteRankIdx,
    uint64_t physicalRowOffset)
{
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    DispatchCopyTargets<ActivationType, QuantScaleType> targets;
    targets.tokenRev = reinterpret_cast<__gm__ ActivationType*>(workspace.routed.gmm1Input.data.get_ptr(buffer) +
                                                                physicalRowOffset * scratch.recvTokenDataBytes);
    if constexpr (!Std::IsSame<QuantScaleType, void>::value) {
        targets.scaleRev = reinterpret_cast<__gm__ QuantScaleType*>(workspace.routed.gmm1Input.scale.get_ptr(buffer) +
                                                                    physicalRowOffset * scratch.revScaleElemCnt *
                                                                        sizeof(QuantScaleType));
    }
    targets.remoteRank = reinterpret_cast<__gm__ ActivationType*>(winRankAddr[remoteRankIdx] + context.quantWinOffset);
    targets.metaInfo = reinterpret_cast<__gm__ int32_t*>(workspace.routing.receivedTokenMetadata.get_ptr(buffer) +
                                                         rowDstOffset * INT32_PER_256B * sizeof(int32_t));
    // tkw=0 的 combine 去重且 dispatch 去重未开（dc 单开）：本基线路径是唯一落地入口，每行把
    // 整 token 权重段写到自己的 revWeights 槽（merge 在 LAST 行上读，LAST 行也经本路径写过）。
    // full 模式走 DispatchOwnedExpertRowsDedup/StoreDedupEntry，由那边写 LAST 槽，与此互斥。
    if (!topkWeightsPrefetch) {
        if (IsCombineDedupOn(params.tilingData->compute.dedupMode)) {
            uint32_t weightAlignInt32 = Ops::Base::CeilAlign(static_cast<uint32_t>(params.tilingData->compute.topK) *
                                                                 static_cast<uint32_t>(sizeof(float)),
                                                             static_cast<uint32_t>(ALIGN_32)) /
                                        static_cast<uint32_t>(sizeof(int32_t));
            targets.revWeights = reinterpret_cast<__gm__ int32_t*>(workspace.routing.tokenWeights.get_ptr(buffer) +
                                                                   static_cast<uint64_t>(rowDstOffset) *
                                                                       weightAlignInt32 * sizeof(int32_t));
        }
    }
    return targets;
}

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void CopyTokensAndMetaForDispatch(bool topkWeightsPrefetch, const TokenDispatchConfig& context,
                                                    const Params& params, GM_ADDR* winRankAddr,
                                                    TokenDispatchScratch<ActivationType>& scratch, int32_t rowDstOffset,
                                                    int32_t remoteRankIdx, int32_t copyStartIdx, int32_t copyNum,
                                                    uint64_t physicalRowOffset, int32_t dstStride = 1)
{
    int32_t bufferCount = context.bufferConfig.bufferCount;
    DispatchCopyTargets<ActivationType, QuantScaleType> targets =
        CreateDispatchCopyTargets<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, winRankAddr, scratch, rowDstOffset, remoteRankIdx, physicalRowOffset);

    int32_t firstTopkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx));
    FetchDispatchTokenAndMetaInfo<false>(topkWeightsPrefetch, context, params, scratch, 0, firstTopkIndex,
                                         remoteRankIdx, targets.remoteRank);

    int32_t firstUseEnd = copyNum < bufferCount ? copyNum : bufferCount;
    for (int32_t issueIdx = 1; issueIdx < firstUseEnd; ++issueIdx) {
        int32_t copyIdx = issueIdx - 1;
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + issueIdx));
        FetchDispatchTokenAndMetaInfo<false>(topkWeightsPrefetch, context, params, scratch, issueIdx, topkIndex,
                                             remoteRankIdx, targets.remoteRank);
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, scratch, copyIdx, targets.tokenRev, targets.scaleRev,
            targets.metaInfo, targets.revWeights, copyStartIdx, copyIdx, dstStride);
    }

    for (int32_t issueIdx = bufferCount; issueIdx < copyNum; ++issueIdx) {
        int32_t copyIdx = issueIdx - 1;
        int32_t issueBufferIdx = issueIdx % bufferCount;
        int32_t copyBufferIdx = copyIdx % bufferCount;
        int32_t topkIndex = static_cast<int32_t>(scratch.validTopkIndexTensor.Read(copyStartIdx + issueIdx));
        FetchDispatchTokenAndMetaInfo<true>(topkWeightsPrefetch, context, params, scratch, issueBufferIdx, topkIndex,
                                            remoteRankIdx, targets.remoteRank);
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, scratch, copyBufferIdx, targets.tokenRev, targets.scaleRev,
            targets.metaInfo, targets.revWeights, copyStartIdx, copyIdx, dstStride);
    }

    StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType>(
        topkWeightsPrefetch, context, params, scratch, (copyNum - 1) % bufferCount, targets.tokenRev, targets.scaleRev,
        targets.metaInfo, targets.revWeights, copyStartIdx, copyNum - 1, dstStride);

    for (int32_t bufferIdx = 0; bufferIdx < firstUseEnd; ++bufferIdx) {
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        PipeWait<PIPE_MTE3, PIPE_MTE2>(eventId);
        PipeWait<PIPE_MTE3, PIPE_S>(eventId);
    }
}

// 发布一个 source-rank 段覆盖到的 GMM1 tile ready 计数。
__aicore__ inline void PublishGmm1TileReady(const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                            uint32_t localExpertId, int32_t gmm1TileRowCount,
                                            int32_t segmentExpertRowBegin, int32_t segmentExpertRowEnd)
{
    const auto& workspace = params.workspace.layout;
    const auto& buffer = params.workspace.base;
    if (segmentExpertRowBegin >= segmentExpertRowEnd) {
        return;
    }
    PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID5>();
    __gm__ int32_t* gmm1TileReadyCount =
        workspace.sync.dispatchReady.get_ptr<int32_t>(buffer) +
        static_cast<uint64_t>(localExpertId) * syncLayout.dispatchFlagSlotCountPerExpert;
    int32_t firstTileIdx = segmentExpertRowBegin / gmm1TileRowCount;
    int32_t lastTileIdx = (segmentExpertRowEnd - 1) / gmm1TileRowCount;
    for (int32_t tileIdx = firstTileIdx; tileIdx <= lastTileIdx; ++tileIdx) {
        int32_t tileExpertRowBegin = tileIdx * gmm1TileRowCount;
        int32_t tileExpertRowEnd = tileExpertRowBegin + gmm1TileRowCount;
        int32_t overlapRowBegin =
            segmentExpertRowBegin > tileExpertRowBegin ? segmentExpertRowBegin : tileExpertRowBegin;
        int32_t overlapRowEnd = segmentExpertRowEnd < tileExpertRowEnd ? segmentExpertRowEnd : tileExpertRowEnd;
        atomicAdd(gmm1TileReadyCount + static_cast<int64_t>(tileIdx) * INT_CACHELINE, overlapRowEnd - overlapRowBegin);
    }
}

// 每个 GMM1 N tile 读取完整的 Dispatch 行及 scale。
// 复用行的全部写入者观察到旧代消费计数后，新代 ready 计数才能达到目标值。
__aicore__ inline void WaitForDispatchRingRowsReuse(const Params& params, uint64_t logicalRow, uint32_t rows)
{
    const auto& compute = params.tilingData->compute;
    auto* consumed = params.workspace.layout.mte.sync.gmm1ConsumedRowTiles.get_ptr<int32_t>(params.workspace.base);
    if (unlikely(consumed == nullptr || rows == 0U)) {
        return;
    }
    const uint64_t nTiles =
        Ops::Base::CeilDiv(static_cast<uint64_t>(compute.hiddenDim), static_cast<uint64_t>(L1_TILE_N));
    const uint64_t end = logicalRow + rows;
    while (logicalRow < end) {
        const uint64_t epoch = logicalRow / compute.ring.rows;
        if (epoch != 0U) {
            const uint64_t slot = logicalRow % compute.ring.rows / L1_TILE_M_256;
            WaitUntilGmFlagEquals(consumed + slot * INT_CACHELINE,
                                  static_cast<int32_t>(static_cast<uint32_t>(epoch * nTiles)));
        }
        logicalRow = (logicalRow / L1_TILE_M_256 + 1U) * L1_TILE_M_256;
    }
}

/*
 * 按单张源卡紧凑路由索引中的连续序号区间，搬运 token 和元数据。
 * compact index 已按 [expert][source rank] 分槽保存，因此这里只需按 ordinal 分批顺序读取，无需再次筛选 mask。
 */
template <typename ActivationType, typename QuantScaleType>
__aicore__ inline int32_t DispatchRankTokens(bool topkWeightsPrefetch, uint32_t indexBytes,
                                             const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                             const Params& params, GM_ADDR* winRankAddr,
                                             TokenDispatchScratch<ActivationType>& scratch, uint32_t localExpertId,
                                             int32_t expertGlobalRowBegin, uint32_t remoteRankIdx,
                                             int32_t rankSegmentRowBegin, int32_t segmentMatchOrdinalBegin,
                                             int32_t segmentMatchOrdinalEnd, uint64_t paddedExpertRowBegin,
                                             int32_t dstStride = 1)
{
    // rankSegmentRowBegin 是 segmentMatchOrdinalBegin 那一条 route 的专家内目标行基；
    // 第 j 条 route 的目标行 = rankSegmentRowBegin + (j - segmentMatchOrdinalBegin) * dstStride。
    // dstStride=1 即原连续布局；行交织开启时首行与 stride 由调用方的 phase 公式给出。
    const auto& peermem = params.communication.layout;
    const auto& commBuffer = params.communication.base;
    const MegaMoeDispatchBufferConfig& bufferConfig = context.bufferConfig;
    int32_t processedRouteCount = 0;
    int32_t dispatchedRowCount = 0;
    __gm__ uint8_t* routeIndicesGm = nullptr;
    while (processedRouteCount < segmentMatchOrdinalEnd - segmentMatchOrdinalBegin) {
        int32_t remainingRouteCount = segmentMatchOrdinalEnd - segmentMatchOrdinalBegin - processedRouteCount;
        int32_t batchDispatchRowCount = remainingRouteCount < bufferConfig.routeItemsPerBatch ?
                                            remainingRouteCount :
                                            bufferConfig.routeItemsPerBatch;
        int32_t routeOrdinal = segmentMatchOrdinalBegin + processedRouteCount;
        // 直接定位当前专家、source rank 的 route ordinal，不再扫描完整 topK mask。
        uint64_t slotOffset =
            (static_cast<uint64_t>(localExpertId) * common.worldSize + remoteRankIdx) * context.routeIndexAlignSize;
        routeIndicesGm = reinterpret_cast<__gm__ uint8_t*>(peermem.maskRecv.get_ptr(commBuffer) + slotOffset +
                                                           static_cast<uint64_t>(routeOrdinal) * indexBytes);

        CopyGmToUb(scratch.validTopkIndexTensor.data, routeIndicesGm,
                   static_cast<uint32_t>(batchDispatchRowCount) * scratch.validTopkIndexTensor.elementBytes);
        PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>();
        // route ordinal 决定专家输出行位置；源 ordinal 仍连续分批读，只有写出目标按 stride 散布。
        int32_t rowInExpert = rankSegmentRowBegin + (routeOrdinal - segmentMatchOrdinalBegin) * dstStride;
        int32_t dispatchDstRowBegin = rowInExpert + expertGlobalRowBegin;
        const bool dispatchRingEnabled =
            MegaMoeHardwarePolicy::VECTOR_CORE_COUNT_PER_CUBE == 2U && params.tilingData->compute.ring.dispatch;
        const uint64_t logicalRowBegin = paddedExpertRowBegin + static_cast<uint64_t>(rowInExpert);
        uint64_t physicalRowOffset = static_cast<uint64_t>(dispatchDstRowBegin);
        if (dispatchRingEnabled) {
            const uint64_t ringRows = params.tilingData->compute.ring.rows;
            physicalRowOffset = CalcMteRingPhysicalRow(logicalRowBegin, ringRows);
            if (dstStride > 1) {
                // 散布批不得越过 ring 末尾：按首行物理位置收缩批长，下一批重新取模。
                int32_t ringBatchCap =
                    static_cast<int32_t>((ringRows - 1U - physicalRowOffset) / static_cast<uint64_t>(dstStride)) + 1;
                batchDispatchRowCount = batchDispatchRowCount < ringBatchCap ? batchDispatchRowCount : ringBatchCap;
            }
        }
        // ring 复用等待按本批实际跨越的行区间：散布批的跨度是 (批长-1)*stride+1，
        // 必须覆盖批内每个 256 行槽，否则会写进上一圈尚未被 GMM1 消费的槽。
        const uint32_t reuseRowSpan = dstStride > 1 ?
                                          static_cast<uint32_t>((batchDispatchRowCount - 1) * dstStride + 1) :
                                          static_cast<uint32_t>(batchDispatchRowCount);
        WaitForDispatchRingRowsReuse(params, logicalRowBegin, reuseRowSpan);
        CopyTokensAndMetaForDispatch<ActivationType, QuantScaleType>(
            topkWeightsPrefetch, context, params, winRankAddr, scratch, dispatchDstRowBegin, remoteRankIdx, 0,
            batchDispatchRowCount, physicalRowOffset, dstStride);
        processedRouteCount += batchDispatchRowCount;
        dispatchedRowCount += batchDispatchRowCount;
    }

    return dispatchedRowCount;
}

/*
 * 在当前专家的 source-rank 累计行数中二分查找 globalRowIdx 所属的首个 rank。
 * 返回值作为 DispatchOwnedExpertRows 的扫描起点，后续只访问与本核范围相交的连续 rank 段。
 */
template <typename ActivationType>
__aicore__ inline uint32_t FindDispatchSourceRank(const MoeStageCommonConfig& common,
                                                  const TokenDispatchScratch<ActivationType>& scratch,
                                                  uint32_t localExpertId, uint32_t globalRowIdx)
{
    uint32_t expertRankBegin = localExpertId * common.worldSize;
    uint32_t searchBegin = expertRankBegin;
    uint32_t searchEnd = expertRankBegin + common.worldSize;
    while (searchBegin < searchEnd) {
        uint32_t middle = searchBegin + (searchEnd - searchBegin) / 2U;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[middle]);
        if (rankGlobalRowEnd <= globalRowIdx) {
            searchBegin = middle + 1U;
        } else {
            searchEnd = middle;
        }
    }
    return searchBegin - expertRankBegin;
}

// 仅对有行的专家调用。单源专家的完整前缀只含起点和终点，两者之间的值说明至少有两个源。
template <typename ActivationType>
__aicore__ inline uint32_t FindSingleDispatchSourceRank(const TokenDispatchScratch<ActivationType>& scratch,
                                                        uint32_t prefixBase, uint32_t ranks, uint32_t expertBegin)
{
    uint32_t first = 0U;
    uint32_t last = ranks - 1U;
    const uint32_t expertEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixBase + last]);
    while (first < last) {
        const uint32_t mid = first + (last - first) / 2U;
        const uint32_t end = static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixBase + mid]);
        if (end == expertBegin) {
            first = mid + 1U;
        } else if (end == expertEnd) {
            last = mid;
        } else {
            return ranks;
        }
    }
    return first;
}

struct DispatchSourcePhase {
    uint64_t sources;
    uint32_t ordinalEnd;
};

struct DispatchSourceBatch {
    uint32_t rank;
    uint32_t dstRow;
    uint32_t ordinal;
    uint32_t rows;
};

// 在同一专家、同一就绪块、同一活跃源集合内，把领工序号按源排列；目标行仍按源轮流排列。
__aicore__ inline DispatchSourceBatch GetDispatchSourceBatch(uint64_t sources, uint32_t ranks, uint32_t active,
                                                             uint32_t phaseBegin, uint32_t ordinalBase,
                                                             uint32_t windowBegin, uint32_t windowEnd, uint32_t workRow,
                                                             uint32_t workEnd)
{
    const uint32_t width = windowEnd - windowBegin;
    const uint32_t shortRows = width / active;
    const uint32_t longLanes = width % active;
    const uint32_t longRows = (shortRows + 1U) * longLanes;
    const uint32_t offset = workRow - windowBegin;
    const bool inLong = offset < longRows;
    // 窗口短于源数时，全部有效工作都落在长段，分母仍为一。
    const uint32_t laneRows = shortRows + static_cast<uint32_t>(inLong);
    const uint32_t relative = inLong ? offset : offset - longRows;
    const uint32_t lane = (inLong ? 0U : longLanes) + relative / laneRows;
    const uint32_t inLane = relative % laneRows;
    const uint32_t dstRow = windowBegin + lane + inLane * active;
    const uint32_t phaseOffset = dstRow - phaseBegin;
    uint32_t sourceSlot = phaseOffset % active;
    uint32_t rank = sourceSlot;
    if (active != ranks) {
        for (; sourceSlot != 0U; --sourceSlot) {
            sources &= sources - 1U;
        }
        rank = static_cast<uint32_t>(__builtin_ctzll(sources));
    }
    const uint32_t remaining = laneRows - inLane;
    return {rank, dstRow, ordinalBase + phaseOffset / active,
            remaining < workEnd - workRow ? remaining : workEnd - workRow};
}

template <typename ActivationType>
__aicore__ inline DispatchSourcePhase GetDispatchSourcePhase(const TokenDispatchScratch<ActivationType>& scratch,
                                                             uint32_t prefixBase, uint32_t ranks, uint32_t expertBegin,
                                                             uint32_t ordinal)
{
    // 本批索引尚未搬入，暂借其对齐的 UB；标量取完结果后才允许下一批覆盖。
    auto* out = reinterpret_cast<__ubuf__ DispatchPhaseUb*>(scratch.validTopkIndexTensor.data);
    PipeFence<PIPE_S, PIPE_V, SYNC_EVENT_ID4>();
    GetDispatchPhaseVF(reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor + prefixBase), out, expertBegin,
                       ranks, ordinal);
    PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID4>();
    DispatchSourcePhase phase{(static_cast<uint64_t>(out->highSources) << 32U) | out->lowSources, out->ordinalEnd};

    PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID4>();
    return phase;
}

#ifdef MEGA_MOE_ARCH35_DEVICE
__aicore__ inline int32_t CeilDivNonNegative(int32_t value, int32_t divisor)
{
    return value > 0 ? (value + divisor - 1) / divisor : 0;
}

__aicore__ inline DispatchSourceRows GetDispatchSourceRows(const DispatchInterleavePhase& phase, uint32_t source,
                                                           int32_t rowBegin, int32_t rowEnd)
{
    const uint64_t sourceBit = uint64_t{1} << source;
    if ((phase.sources & sourceBit) == 0U) {
        return {};
    }
    const int32_t firstRow =
        phase.rowBegin + static_cast<int32_t>(__builtin_popcountll(phase.sources & (sourceBit - 1U)));
    const int32_t begin = phase.ordinalBegin + CeilDivNonNegative(rowBegin - firstRow, phase.activeSources);
    const int32_t end = phase.ordinalBegin + CeilDivNonNegative(rowEnd - firstRow, phase.activeSources);
    return {firstRow + (begin - phase.ordinalBegin) * phase.activeSources, begin, end};
}

__simd_vf__ inline void CompactDispatchWriteBatch(__ubuf__ uint8_t* records, __ubuf__ uint8_t* scales, uint32_t rows,
                                                  uint32_t recordBytes, uint32_t tokenBytes, uint32_t scaleOffset,
                                                  uint32_t scaleBytes)
{
    const uint32_t vectorBytes = static_cast<uint32_t>(asc_get_vf_len());
    vector_store_unalign scaleState;
    auto* output = scales;
    for (uint32_t row = 0U; row < rows; ++row) {
        auto* input = records + row * recordBytes;
        uint32_t remaining = scaleBytes;
        for (uint32_t offset = 0U; offset < scaleBytes; offset += vectorBytes) {
            vector_uint8_t value;
            asc_loadalign(value, input + scaleOffset + offset);
            const uint32_t count = remaining < vectorBytes ? remaining : vectorBytes;
            asc_storeunalign_postupdate(output, scaleState, value, count);
            remaining -= count;
        }
        remaining = tokenBytes;
        for (uint32_t offset = 0U; offset < tokenBytes; offset += vectorBytes) {
            vector_uint8_t value;
            auto mask = asc_update_mask_b8(remaining);
            asc_loadalign(value, input + offset);
            asc_storealign(records + row * tokenBytes + offset, value, mask);
        }
    }
    asc_storeunalign_post_postupdate(output, scaleState, 0);
}

template <typename ActivationType>
__aicore__ inline DispatchWriteBatch BindDispatchWriteBatch(const TokenDispatchConfig& context,
                                                            const TokenDispatchScratch<ActivationType>& scratch,
                                                            WorkRange rows, uint64_t physicalRow, uint32_t sequence)
{
    const uint32_t slot = sequence % DISPATCH_WRITE_BATCH_BUFFER_COUNT;
    auto* records =
        reinterpret_cast<__ubuf__ uint8_t*>(scratch.copyTmpBaseAddr + slot * context.bufferConfig.copyBufferBytes);
    auto* scales = records + DISPATCH_WRITE_BATCH_ROWS * context.quantTokenScaleAlignBytes;
    auto* metadata = reinterpret_cast<__ubuf__ int32_t*>(
        scales + Ops::Base::CeilAlign(DISPATCH_WRITE_BATCH_ROWS * static_cast<uint32_t>(scratch.revScaleElemCnt),
                                      static_cast<uint32_t>(ALIGN_32)));
    return {rows,   physicalRow, static_cast<TEventID>(slot), sequence >= DISPATCH_WRITE_BATCH_BUFFER_COUNT, records,
            scales, metadata};
}

template <typename ActivationType>
__aicore__ inline void LoadDispatchBatchIndices(const TokenDispatchConfig& context, const Params& params,
                                                TokenDispatchScratch<ActivationType>& scratch, uint32_t expert,
                                                const DispatchInterleavePhase& phase, WorkRange window)
{
    uint32_t indexOffset = 0U;
    const uint32_t indexBytes = scratch.validTopkIndexTensor.elementBytes;
    for (uint32_t served = 0U; served < phase.rankCount; ++served) {
        const uint32_t source = (served + phase.rotation) % phase.rankCount;
        const auto rows = GetDispatchSourceRows(phase, source, window.start, window.start + window.count);
        if (rows.begin == rows.end) {
            continue;
        }
        const uint64_t offset =
            (static_cast<uint64_t>(expert) * phase.rankCount + source) * context.routeIndexAlignSize +
            static_cast<uint64_t>(rows.begin) * indexBytes;
        CopyGmToUb(scratch.validTopkIndexTensor.data + indexOffset * indexBytes,
                   params.communication.layout.maskRecv.get_ptr(params.communication.base) + offset,
                   static_cast<uint32_t>(rows.end - rows.begin) * indexBytes);
        indexOffset += Ops::Base::CeilAlign(static_cast<uint32_t>(rows.end - rows.begin),
                                            static_cast<uint32_t>(ALIGN_32) / indexBytes);
    }
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID4>();
}

template <typename ActivationType>
__aicore__ inline void FetchDispatchWriteBatch(const TokenDispatchConfig& context, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t expert, const DispatchInterleavePhase& phase, WorkRange window,
                                               const DispatchWriteBatch& batch)
{
    if (batch.reuse) {
        PipeWait<PIPE_MTE3, PIPE_MTE2>(batch.event);
    }
    const uint32_t indexBytes = scratch.validTopkIndexTensor.elementBytes;
    const uint32_t topK = static_cast<uint32_t>(params.tilingData->compute.topK);
    const bool flatRouteIndex = IsFlatRouteIndexReuseShape(params);
    bool metadataWritable = !batch.reuse;
    uint32_t indexOffset = 0U;
    for (uint32_t served = 0U; served < phase.rankCount; ++served) {
        const uint32_t source = (served + phase.rotation) % phase.rankCount;
        const auto cached = GetDispatchSourceRows(phase, source, window.start, window.start + window.count);
        const auto rows = GetDispatchSourceRows(phase, source, batch.rows.start, batch.rows.start + batch.rows.count);
        for (int32_t ordinal = rows.begin; ordinal < rows.end; ++ordinal) {
            const uint32_t row = rows.firstRow + (ordinal - rows.begin) * phase.activeSources - batch.rows.start;
            const int32_t topkIndex = scratch.validTopkIndexTensor.Read(indexOffset + ordinal - cached.begin);
            const int32_t token = topkIndex / static_cast<int32_t>(topK);
            CopyGmToUb(batch.records + row * context.quantTokenScaleAlignBytes,
                       winRankAddr[source] + context.quantWinOffset +
                           static_cast<uint64_t>(token) * context.quantTokenScaleAlignBytes,
                       context.quantTokenScaleAlignBytes);
            if (!metadataWritable) {
                PipeWait<PIPE_MTE3, PIPE_S>(batch.event);
                metadataWritable = true;
            }
            StoreDispatchTokenMetadata(batch.metadata + row * INT32_PER_256B, source, token, topkIndex, topK,
                                       flatRouteIndex);
        }
        indexOffset += Ops::Base::CeilAlign(static_cast<uint32_t>(cached.end - cached.begin),
                                            static_cast<uint32_t>(ALIGN_32) / indexBytes);
    }
    PipeNotify<PIPE_S, PIPE_MTE3>(batch.event);
}

template <typename ActivationType>
__aicore__ inline void StoreDispatchWriteBatch(const TokenDispatchConfig& context, const Params& params,
                                               const TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t expertGlobalRowBegin, const DispatchWriteBatch& batch)
{
    const uint32_t scaleBytes = static_cast<uint32_t>(scratch.revScaleElemCnt);
    PipeNotify<PIPE_MTE2, PIPE_V>(batch.event);
    PipeWait<PIPE_MTE2, PIPE_V>(batch.event);
    asc_vf_call<CompactDispatchWriteBatch>(
        batch.records, batch.scales, batch.rows.count, context.quantTokenScaleAlignBytes,
        static_cast<uint32_t>(scratch.recvTokenDataBytes), context.quantTokenAlignBytes, scaleBytes);
    PipeNotify<PIPE_V, PIPE_MTE3>(batch.event);
    PipeWait<PIPE_V, PIPE_MTE3>(batch.event);
    const auto& layout = params.workspace.layout;
    auto* base = params.workspace.base;
    CopyUbToGm(layout.routed.gmm1Input.data.get_ptr(base) + batch.physicalRow * scratch.recvTokenDataBytes,
               batch.records, batch.rows.count * static_cast<uint32_t>(scratch.recvTokenDataBytes));
    CopyUbToGm(layout.routed.gmm1Input.scale.get_ptr(base) + batch.physicalRow * scaleBytes, batch.scales,
               batch.rows.count * scaleBytes);
    PipeWait<PIPE_S, PIPE_MTE3>(batch.event);
    CopyUbToGm(layout.routing.receivedTokenMetadata.get_ptr(base) +
                   (static_cast<uint64_t>(expertGlobalRowBegin) + batch.rows.start) * INT32_PER_256B * sizeof(int32_t),
               batch.metadata, batch.rows.count * INT32_PER_256B * sizeof(int32_t));
    PipeNotify<PIPE_MTE3, PIPE_MTE2>(batch.event);
    PipeNotify<PIPE_MTE3, PIPE_S>(batch.event);
}

template <typename ActivationType>
__aicore__ inline void DispatchInterleavedWriteBatches(const TokenDispatchConfig& context, const Params& params,
                                                       GM_ADDR* winRankAddr,
                                                       TokenDispatchScratch<ActivationType>& scratch, uint32_t expert,
                                                       const ExpertDispatchCoreRange& coreRange,
                                                       const DispatchInterleavePhase& phase, WorkRange rows,
                                                       uint32_t& sequence)
{
    const uint32_t alignment = static_cast<uint32_t>(ALIGN_32) / scratch.validTopkIndexTensor.elementBytes;
    const uint32_t capacity = context.bufferConfig.routeItemsPerBatch;
    const uint32_t windowRows = capacity >= phase.activeSources * alignment ?
                                    capacity - phase.activeSources * (alignment - 1U) :
                                    capacity / alignment;
    uint32_t cursor = rows.start;
    const uint32_t end = rows.start + rows.count;
    while (cursor < end) {
        const WorkRange window{cursor, windowRows < end - cursor ? windowRows : end - cursor};
        LoadDispatchBatchIndices(context, params, scratch, expert, phase, window);
        while (cursor < window.start + window.count) {
            uint32_t count = window.start + window.count - cursor;
            count = count < DISPATCH_WRITE_BATCH_ROWS ? count : DISPATCH_WRITE_BATCH_ROWS;
            const uint64_t logicalRow = coreRange.paddedExpertRowBegin + cursor;
            uint64_t physicalRow = static_cast<uint64_t>(coreRange.expertGlobalRowBegin) + cursor;
            if (params.tilingData->compute.ring.dispatch) {
                const uint64_t ringRows = params.tilingData->compute.ring.rows;
                physicalRow = CalcMteRingPhysicalRow(logicalRow, ringRows);
                const uint32_t tail = static_cast<uint32_t>(ringRows - physicalRow);
                count = count < tail ? count : tail;
            }
            WaitForDispatchRingRowsReuse(params, logicalRow, count);
            const auto batch = BindDispatchWriteBatch(context, scratch, {cursor, count}, physicalRow, sequence++);
            FetchDispatchWriteBatch(context, params, winRankAddr, scratch, expert, phase, window, batch);
            StoreDispatchWriteBatch(context, params, scratch, coreRange.expertGlobalRowBegin, batch);
            cursor += count;
        }
    }
}

// 分批路径按连续目标行领工，来源集合与阶段边界复用主线规划器。
template <typename ActivationType>
__aicore__ inline int32_t DispatchInterleavedExpertRows(const TokenDispatchConfig& context,
                                                        const MoeStageCommonConfig& common, const Params& params,
                                                        GM_ADDR* winRankAddr,
                                                        TokenDispatchScratch<ActivationType>& scratch, uint32_t expert,
                                                        const ExpertDispatchCoreRange& coreRange)
{
    DispatchInterleavePhase phase;
    phase.rankCount = common.worldSize;
    phase.rotation = context.sourceRotation;
    int32_t dispatchedRows = 0;
    uint32_t sequence = 0U;
    while (phase.rowBegin < static_cast<int32_t>(coreRange.localExpertRowEnd)) {
        const auto sourcePhase = GetDispatchSourcePhase(scratch, expert * phase.rankCount, phase.rankCount,
                                                        coreRange.expertGlobalRowBegin, phase.ordinalBegin);
        phase.sources = sourcePhase.sources;
        phase.activeSources = static_cast<int32_t>(__builtin_popcountll(phase.sources));
        if (phase.activeSources == 0) {
            break;
        }
        const int32_t phaseEnd =
            phase.rowBegin + (static_cast<int32_t>(sourcePhase.ordinalEnd) - phase.ordinalBegin) * phase.activeSources;
        const int32_t begin = static_cast<int32_t>(coreRange.localExpertRowBegin) > phase.rowBegin ?
                                  static_cast<int32_t>(coreRange.localExpertRowBegin) :
                                  phase.rowBegin;
        const int32_t end = static_cast<int32_t>(coreRange.localExpertRowEnd) < phaseEnd ?
                                static_cast<int32_t>(coreRange.localExpertRowEnd) :
                                phaseEnd;
        if (begin < end) {
            DispatchInterleavedWriteBatches(context, params, winRankAddr, scratch, expert, coreRange, phase,
                                            {static_cast<uint32_t>(begin), static_cast<uint32_t>(end - begin)},
                                            sequence);
            dispatchedRows += end - begin;
        }
        phase.rowBegin = phaseEnd;
        phase.ordinalBegin = static_cast<int32_t>(sourcePhase.ordinalEnd);
    }
    for (uint32_t slot = 0U; slot < sequence && slot < DISPATCH_WRITE_BATCH_BUFFER_COUNT; ++slot) {
        PipeWait<PIPE_MTE3, PIPE_MTE2>(static_cast<TEventID>(slot));
        PipeWait<PIPE_MTE3, PIPE_S>(static_cast<TEventID>(slot));
    }
    return dispatchedRows;
}
#endif

/*
 * 搬运当前物理 AIV1 在一个专家内负责的连续 row。
 * 该范围先按 source-rank prefix 拆段，再从 compact index 槽搬运 token/metadata；全部 rank 段完成后，
 * 按实际覆盖行数累加 GMM1 tile ready。AtomicAdd 允许同一 tile 被多个 range 分段发布。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM>
__aicore__ inline void DispatchOwnedExpertRows(bool topkWeightsPrefetch, uint32_t indexBytes,
                                               const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                               const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t localExpertId, const ExpertDispatchCoreRange& coreRange,
                                               const ExpertTokenRange& range)
{
    constexpr int32_t gmm1TileRowCount = static_cast<int32_t>(PipelineTileM);
    uint32_t coreGlobalRowBegin = coreRange.expertGlobalRowBegin + coreRange.localExpertRowBegin;
    uint32_t coreGlobalRowEnd = coreRange.expertGlobalRowBegin + coreRange.localExpertRowEnd;
    int32_t dispatchedRowCount = 0;
#ifdef MEGA_MOE_ARCH35_DEVICE
    if (context.writeBatch) {
        dispatchedRowCount =
            DispatchInterleavedExpertRows(context, common, params, winRankAddr, scratch, localExpertId, coreRange);
        PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                             static_cast<int32_t>(coreRange.localExpertRowBegin),
                             static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
        return;
    }
#endif
    const uint32_t prefixBase = localExpertId * common.worldSize;
    const bool interleaved = context.rowOrder == DispatchRowOrder::Interleaved;
    // 按整个专家判定来源，接收截断或本核只领到一行时也不能把多源误判为单源。
    uint32_t sourceRankIdx = interleaved ? FindSingleDispatchSourceRank(scratch, prefixBase, common.worldSize,
                                                                        coreRange.expertGlobalRowBegin) :
                                           FindDispatchSourceRank(common, scratch, localExpertId, coreGlobalRowBegin);
    if (interleaved && sourceRankIdx == common.worldSize) {
        const auto readPhase = [&](uint32_t ordinal) __attribute__((cce_aicore))
        {
            return GetDispatchSourcePhase(scratch, prefixBase, common.worldSize, coreRange.expertGlobalRowBegin,
                                          ordinal);
        };
        DispatchSourcePhase phase = readPhase(0U);
        const uint64_t clippedEnd =
            range.end.globalTokenIndex < context.maxOutputSize ? range.end.globalTokenIndex : context.maxOutputSize;
        const uint32_t sliceBegin =
            range.begin.globalTokenIndex > coreRange.expertGlobalRowBegin ?
                static_cast<uint32_t>(range.begin.globalTokenIndex - coreRange.expertGlobalRowBegin) :
                0U;
        const uint32_t sliceEnd = static_cast<uint32_t>(clippedEnd - coreRange.expertGlobalRowBegin);
        uint32_t ordinalBase = 0U;
        uint32_t phaseBegin = 0U;
        while (phase.sources != 0U) {
            const uint32_t active = static_cast<uint32_t>(__builtin_popcountll(phase.sources));
            const uint32_t phaseEnd = phaseBegin + (phase.ordinalEnd - ordinalBase) * active;
            const uint32_t begin = phaseBegin > sliceBegin ? phaseBegin : sliceBegin;
            const uint32_t end = phaseEnd < sliceEnd ? phaseEnd : sliceEnd;
            uint32_t workRow = coreRange.localExpertRowBegin > begin ? coreRange.localExpertRowBegin : begin;
            const uint32_t workEnd = coreRange.localExpertRowEnd < end ? coreRange.localExpertRowEnd : end;
            while (workRow < workEnd) {
                const uint32_t tileBegin = workRow / PipelineTileM * PipelineTileM;
                const uint32_t windowBegin = tileBegin > begin ? tileBegin : begin;
                const uint32_t windowEnd = end - tileBegin < PipelineTileM ? end : tileBegin + PipelineTileM;
                const auto batch = GetDispatchSourceBatch(phase.sources, common.worldSize, active, phaseBegin,
                                                          ordinalBase, windowBegin, windowEnd, workRow, workEnd);
                dispatchedRowCount += DispatchRankTokens<ActivationType, QuantScaleType>(
                    topkWeightsPrefetch, indexBytes, context, common, params, winRankAddr, scratch, localExpertId,
                    static_cast<int32_t>(coreRange.expertGlobalRowBegin), batch.rank, batch.dstRow, batch.ordinal,
                    batch.ordinal + batch.rows, coreRange.paddedExpertRowBegin, active);
                workRow += batch.rows;
            }
            if (phaseEnd >= coreRange.localExpertRowEnd) {
                break;
            }
            phaseBegin = phaseEnd;
            ordinalBase = phase.ordinalEnd;
            phase = readPhase(ordinalBase);
        }
        // 重排限定在单个就绪块内，本核对每个块的贡献行数仍等于原领工区间的交集。
        PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                             static_cast<int32_t>(coreRange.localExpertRowBegin),
                             static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
        return;
    }
    while (sourceRankIdx < common.worldSize) {
        uint32_t prefixIndex = prefixBase + sourceRankIdx;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixIndex]);
        uint32_t rankGlobalRowBegin =
            prefixIndex == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor[prefixIndex - 1U]);
        if (rankGlobalRowBegin >= coreGlobalRowEnd) {
            break;
        }

        uint32_t overlapGlobalRowBegin =
            coreGlobalRowBegin > rankGlobalRowBegin ? coreGlobalRowBegin : rankGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = coreGlobalRowEnd < rankGlobalRowEnd ? coreGlobalRowEnd : rankGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            int32_t rankDispatchedRowCount = DispatchRankTokens<ActivationType, QuantScaleType>(
                topkWeightsPrefetch, indexBytes, context, common, params, winRankAddr, scratch, localExpertId,
                static_cast<int32_t>(coreRange.expertGlobalRowBegin), sourceRankIdx,
                static_cast<int32_t>(overlapGlobalRowBegin - coreRange.expertGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowBegin - rankGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowEnd - rankGlobalRowBegin), coreRange.paddedExpertRowBegin);
            dispatchedRowCount += rankDispatchedRowCount;
        }
        ++sourceRankIdx;
    }
    // 所有 source-rank 子段完成后统一发布本核贡献；GMM1 按 tile 累计到完整行数后即可启动。
    PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
}

/*
 * Dispatch 唯一执行入口：搬运调用方给定的左闭右开专家 token 范围，并发布 GMM1 tile ready。
 * 调用方负责提前规划范围、推进 WAVE/专家位置以及在必要时恢复 prefix；本函数只做范围裁剪、AIV1 分工、
 * 专家/source-rank 拆段和数据发送。A8W8 可传整 WAVE，W4 也可传单个专家 slice，执行路径完全一致。
 */
// 计算本核负责的全局行区间：先按 maxOutputSize（Dispatch workspace 硬边界）统一裁剪，再对整个
// 输入范围一次连续均分；按全局起点轮转首 owner，避免余数长期集中在低编号 AIV1。
// 返回 false = 本核无行可做。
__aicore__ inline bool CalcDispatchCoreRowRange(const TokenDispatchConfig& context, const BlockJobContext& blockJob,
                                                const ExpertTokenRange& range, uint32_t& coreGlobalRowBegin,
                                                uint32_t& coreGlobalRowEnd)
{
    uint32_t dispatchGlobalRowBegin = static_cast<uint32_t>(
        range.begin.globalTokenIndex < context.maxOutputSize ? range.begin.globalTokenIndex : context.maxOutputSize);
    uint32_t dispatchGlobalRowEnd = static_cast<uint32_t>(
        range.end.globalTokenIndex < context.maxOutputSize ? range.end.globalTokenIndex : context.maxOutputSize);
    if (dispatchGlobalRowEnd <= dispatchGlobalRowBegin) {
        return false;
    }
    uint32_t dispatchRowCount = dispatchGlobalRowEnd - dispatchGlobalRowBegin;
    WorkRange ownedRange =
        GetRotatedBalancedWorkRange(dispatchRowCount, blockJob.jobIndex, blockJob.totalJobs, dispatchGlobalRowBegin);
    if (ownedRange.count == 0U) {
        return false;
    }
    coreGlobalRowBegin = dispatchGlobalRowBegin + ownedRange.start;
    coreGlobalRowEnd = coreGlobalRowBegin + ownedRange.count;
    return true;
}

// dispatch 发布 gate：AIV0 参与建表档，发布任何 tile 前等全体 AIV0 建表完成。

/*
 * count 表的装载与本地计算段（从 PrepareMoeExpertTokenCountTable 提取，语义逐字不变）：
 * 装载原始 count → 逐槽 epoch 到达校验 → 前缀和。不含 GM 发布与 ready 标志。
 * AIV1 经 PrepareMoeExpertTokenCountTable 调用；AIV0 参与去重 prepass 建表时直接调用本函数，
 * 在自己的 UB 里得到一份本地前缀表（发布仍由 AIV1 独担；count 槽只被读，无并发写）。
 */
template <typename ActivationType>
__aicore__ inline uint32_t LoadAndComputeExpertCountTable(const MoeStageCommonConfig& common, const Params& params,
                                                          TokenDispatchScratch<ActivationType>& scratch,
                                                          __ubuf__ TailCountStats* tailStats = nullptr)
{
    const auto& peermem = params.communication.layout;
    const auto& commBuffer = params.communication.base;
    uint32_t rawCountElementCount = common.worldSize * common.moeExpertPerRank;

    /*
     * count 的本轮 epoch 代替入口跨卡握手：发送前已等待全部 MoE 量化和对应 index 写回。
     * 本核已在输入准备阶段更新同步计数，直接读取本核计数生成预期标签。
     * 整表搬入 UB 后批量检查本轮标签，包括零 count；失败退避重试，成功快照直接用于 cumsum。
     */
    auto* syncCountAddr =
        GetSyncCountAddress(peermem.rankSync.get_ptr(commBuffer), MegaMoeHardwarePolicy::GetAivBlockIdx());
    const int32_t syncCount = GmRead(syncCountAddr);
    const uint32_t expectedSyncRoundTag = GetSyncRoundTag(syncCount);
    __gm__ int32_t* peerCountsGm = peermem.expertCountRecv.template get_ptr<int32_t>(commBuffer);
    // MoE 阶段入口已通过 MTE3_MTE2 完成这段 UB 的交接。
    // expertTokenNumsOutTensor 尚未保存输出，首项暂存整表检查结果，不增加 UB 分配。
#ifdef MEGA_MOE_ARCH35_DEVICE
    if (common.worldSize == MTE_TAIL_RANKS) {
        WaitForCountTable<MTE_TAIL_EPOCH_SHIFT>(peerCountsGm, scratch.cumsumInfoTensor,
                                                scratch.expertTokenNumsOutTensor, rawCountElementCount,
                                                expectedSyncRoundTag);
    } else
#endif
    {
        WaitForCountTable(peerCountsGm, scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor,
                          rawCountElementCount, expectedSyncRoundTag);
    }
#ifdef MEGA_MOE_ARCH35_DEVICE
    if (tailStats != nullptr) {
        ComputeExpertCountTablesVF<0x00FFFFFF, false, true>(
            scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, common.moeExpertPerRank, common.worldSize,
            static_cast<uint32_t>(params.tilingData->compute.maxOutputSize), nullptr, tailStats);
    } else
#endif
    {
        ComputeExpertCountTablesVF(scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, common.moeExpertPerRank,
                                   common.worldSize, static_cast<uint32_t>(params.tilingData->compute.maxOutputSize));
    }
    // 后续只使用 UB 结果及 workspace 副本，不再读取 peermem 原始 count 表。
    SyncInterArrive<PIPE_V>(COUNT_TABLE_READ_DONE_FLAG);
    PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID2>();
    return static_cast<uint32_t>(syncCount);
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_TOKEN_DISPATCH_H
