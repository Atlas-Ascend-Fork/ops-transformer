/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYERED_COMBINE_SEND_H
#define MEGA_MOE_LAYERED_COMBINE_SEND_H

#include "../../common/mega_moe_layered_comm.h"
#include "../../common/mega_moe_utils.h"
#include "../../common/mega_moe_copy.h"
#include "../../common/mega_moe_sync.h"
#include "../../common/mega_moe_mxfp8_utils.h"

#if defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
namespace MegaMoeImpl::CombineImpl {

/* 发送到本 Server 中继，metadata 中的 rank 仍表示 token 原始输入卡。 */
template <typename CommPolicy>
__aicore__ inline void CombineSendTokenToRelay(uint32_t batchStart, uint32_t n, uint32_t rankId,
                                               LocalTensor<int32_t>& metaInfoTensor,
                                               const LocalTensor<bfloat16_t>& tokenTensor, const Params& params,
                                               GM_ADDR localSrcPtr, CommPolicy& comm,
                                               LayeredCombineBatchState<CommPolicy>& batchState)
{
    const auto& peermem = params.communication.layout;
    uint32_t originRank = metaInfoTensor.GetValue(batchStart * META_INFO_SIZE + RANK_ID);
    const uint32_t routeIndex = metaInfoTensor.GetValue(batchStart * META_INFO_SIZE + LAYERED_ROUTE_INDEX);
    const uint32_t originServer = originRank / params.tilingData->rankNumPerServer;
    const uint64_t slot = static_cast<uint64_t>(originServer) * params.tilingData->compute.numMaxTokensPerRank *
                              params.tilingData->compute.topK +
                          routeIndex;
    const uint64_t tokenBytes = static_cast<uint64_t>(n) * sizeof(bfloat16_t);
    const uint32_t targetRank = batchState.dstRankId;
    const uint64_t dataOffset = peermem.contribution.offsetBytes + slot * tokenBytes;
    const uint64_t readyOffset = peermem.contributionReady.offsetBytes + slot * sizeof(uint64_t);
    if (targetRank == rankId) {
        // 本地贡献整 token 复制，写回完成后发布 ready。
        __gm__ bfloat16_t* gmm2OutGlobalTensor = nullptr;
        __gm__ bfloat16_t* contributionGlobalTensor = nullptr;
        gmm2OutGlobalTensor = reinterpret_cast<__gm__ bfloat16_t*>(localSrcPtr);
        contributionGlobalTensor =
            reinterpret_cast<__gm__ bfloat16_t*>(GetRankWinAddrWithOffset(targetRank, dataOffset));
        const DataCopyExtParams copyParams{1U, static_cast<uint32_t>(tokenBytes), 0U, 0U, 0U};
        CopyGmToUb(reinterpret_cast<__ubuf__ bfloat16_t*>((tokenTensor).GetPhyAddr()), gmm2OutGlobalTensor,
                   static_cast<uint32_t>(tokenBytes));
        PipeFence<PIPE_MTE2, PIPE_MTE3, SYNC_EVENT_ID2>();
        CopyUbToGm(contributionGlobalTensor, reinterpret_cast<__ubuf__ bfloat16_t*>((tokenTensor).GetPhyAddr()),
                   static_cast<uint32_t>(tokenBytes));
        PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID2>();
        GmWrite(reinterpret_cast<__gm__ uint64_t*>(GetRankWinAddrWithOffset(targetRank, readyOffset)), uint64_t(1));
    } else {
        comm.WriteWithNotifyNbiWithPeriodicCqe(
            targetRank, batchState.batchHandle, GetRankWinAddrWithOffset(targetRank, dataOffset), localSrcPtr,
            static_cast<uint32_t>(tokenBytes), GetRankWinAddrWithOffset(targetRank, readyOffset), uint64_t(1));
        batchState.CountTokenAndCommitIfFull(comm);
    }
}

template <bool IsLocalTarget, typename CommPolicy>
__aicore__ inline void CombineBf16TokenGroup(uint32_t tokenCount, uint32_t n, __ubuf__ const int32_t* metadata,
                                             __ubuf__ bfloat16_t* tokenBuffers, uint32_t bufferStride,
                                             __gm__ bfloat16_t* input, GM_ADDR output, CommPolicy& comm,
                                             LayeredCombineBatchState<CommPolicy>& batchState)
{
    if (tokenCount == 0U) {
        return;
    }
    const uint32_t tokenBytes = n * static_cast<uint32_t>(sizeof(bfloat16_t));
    for (uint32_t token = 0U; token < tokenCount; ++token) {
        const uint64_t outputRow = static_cast<uint32_t>(metadata[token * META_INFO_SIZE + LAYERED_ROUTE_INDEX]);
        auto* src = input + static_cast<uint64_t>(token) * n;
        GM_ADDR dst = output + outputRow * tokenBytes;
        if constexpr (IsLocalTarget) {
            // 本卡按槽交接 MTE2 和 MTE3，可同时搬入和搬出不同 token。
            const uint32_t slot = token % 2U;
            auto* tokenUb = tokenBuffers + slot * bufferStride;
            asc_lock(PIPE_MTE2, slot);
            CopyGmToUb(tokenUb, src, tokenBytes);
            asc_unlock(PIPE_MTE2, slot);
            asc_lock(PIPE_MTE3, slot);
            CopyUbToGm(reinterpret_cast<__gm__ bfloat16_t*>(dst), tokenUb, tokenBytes);
            asc_unlock(PIPE_MTE3, slot);
        } else {
            comm.WriteNbiWithPeriodicCqe(batchState.dstRankId, batchState.batchHandle, dst,
                                         reinterpret_cast<GM_ADDR>(src), tokenBytes);
            batchState.CountTokenAndCommitIfFull(comm);
        }
    }
    if constexpr (IsLocalTarget) {
        // 下一组 metadata 或下一 wave 的激活用 MTE2 复用 UB 前，等待本组最后的搬出完成。
        PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID4>();
    }
}

template <bool IsLocalTarget, typename CommPolicy>
__aicore__ inline void CombineQuantizedTokenGroup(uint8_t quantMode, uint32_t tokenCount, uint32_t n,
                                                  __ubuf__ const int32_t* metadata, __ubuf__ bfloat16_t* tokenBuffers,
                                                  uint32_t bufferStride, __gm__ bfloat16_t* input, GM_ADDR output,
                                                  CommPolicy& comm, LayeredCombineBatchState<CommPolicy>& batchState)
{
    const uint32_t nAlign32 = Ops::Base::CeilAlign(n, static_cast<uint32_t>(ALIGN_32));
    const uint32_t recordBytes = static_cast<uint32_t>(CalcCombineTokenBytes(n, sizeof(bfloat16_t), true));
    auto* floatTemp = reinterpret_cast<__ubuf__ float*>(tokenBuffers + 2U * bufferStride);
    for (uint32_t token = 0U; token < tokenCount; ++token) {
        auto* tokenGm = input + static_cast<uint64_t>(token) * n;
        auto* tokenUb = tokenBuffers + (token % 2U) * bufferStride;
        auto* quantUb = tokenUb + nAlign32;
        PipeFence<PIPE_MTE3, PIPE_MTE2, SYNC_EVENT_ID3>();
        CopyGmToUb(tokenUb, tokenGm, n * static_cast<uint32_t>(sizeof(bfloat16_t)));
        PipeFence<PIPE_MTE2, PIPE_V, SYNC_EVENT_ID4>();
        Mxfp8::QuantMxFp8(quantMode, quantUb, tokenUb, floatTemp, n);
        PipeFence<PIPE_V, PIPE_S, SYNC_EVENT_ID5>();

        const uint64_t outputRow = static_cast<uint32_t>(metadata[token * META_INFO_SIZE + LAYERED_ROUTE_INDEX]);
        GM_ADDR dst = output + outputRow * recordBytes;
        // 远端 WQE 从当前 GMM2 行发送量化记录，本卡直接写入最终槽位。
        GM_ADDR recordGm = IsLocalTarget ? dst : reinterpret_cast<GM_ADDR>(tokenGm);
        CopyUbToGm(recordGm, reinterpret_cast<__ubuf__ uint8_t*>(quantUb), recordBytes);
        PipeFence<PIPE_MTE3, PIPE_S, SYNC_EVENT_ID4>();
        if constexpr (!IsLocalTarget) {
            comm.WriteNbiWithPeriodicCqe(batchState.dstRankId, batchState.batchHandle, dst, recordGm, recordBytes);
            batchState.CountTokenAndCommitIfFull(comm);
        }
    }
}

// 每组搬入一次 metadata，再按数据格式选择对应的 token 循环。
template <bool IsLocalTarget, typename CommPolicy>
__aicore__ inline void CombineTokenGroupToRank(uint8_t quantMode, uint32_t tokenStart, uint32_t tokenCount, uint32_t n,
                                               GM_ADDR gmm2OutAddr, GM_ADDR metaInfoAddr, int64_t ubTensorSize,
                                               const Params& params, CommPolicy& comm,
                                               LayeredCombineBatchState<CommPolicy>& batchState)
{
    const uint32_t rankCountsBytes = Ops::Base::CeilAlign(
        (static_cast<uint32_t>(params.tilingData->compute.epWorldSize) + 1U) * static_cast<uint32_t>(sizeof(int32_t)),
        static_cast<uint32_t>(ALIGN_32));
    auto* metadata = reinterpret_cast<__ubuf__ int32_t*>(ALIGN_512 + rankCountsBytes);
    PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID1>();
    const uint32_t metadataBytes = tokenCount * META_INFO_SIZE * sizeof(int32_t);
    CopyGmToUb(metadata, reinterpret_cast<__gm__ int32_t*>(metaInfoAddr), metadataBytes);
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID3>();

    auto* input = reinterpret_cast<__gm__ bfloat16_t*>(gmm2OutAddr) + static_cast<uint64_t>(tokenStart) * n;
    GM_ADDR output =
        GetRankWinAddrWithOffset(batchState.dstRankId, params.communication.layout.combineSend.offsetBytes);
    auto* tokenBuffers = reinterpret_cast<__ubuf__ bfloat16_t*>(metadata + tokenCount * META_INFO_SIZE);
    const uint32_t bufferStride = static_cast<uint32_t>(ubTensorSize / 2);
    if (quantMode == COMBINE_NO_QUANT) {
        CombineBf16TokenGroup<IsLocalTarget>(tokenCount, n, metadata, tokenBuffers, bufferStride, input, output, comm,
                                             batchState);
    } else {
        CombineQuantizedTokenGroup<IsLocalTarget>(quantMode, tokenCount, n, metadata, tokenBuffers, bufferStride, input,
                                                  output, comm, batchState);
    }
}

template <typename CommPolicy>
__aicore__ inline void CombineTokenGroup(uint8_t quantMode, uint32_t tokenStart, uint32_t tokenCount, uint32_t n,
                                         uint32_t rankId, GM_ADDR gmm2OutAddr, GM_ADDR metaInfoAddr,
                                         int64_t ubTensorSize, const Params& params, CommPolicy& comm,
                                         LayeredCombineBatchState<CommPolicy>& batchState)
{
    if (batchState.dstRankId == rankId) {
        CombineTokenGroupToRank<true>(quantMode, tokenStart, tokenCount, n, gmm2OutAddr, metaInfoAddr, ubTensorSize,
                                      params, comm, batchState);
    } else {
        CombineTokenGroupToRank<false>(quantMode, tokenStart, tokenCount, n, gmm2OutAddr, metaInfoAddr, ubTensorSize,
                                       params, comm, batchState);
    }
}

/*
 * Server 去重发送 BF16 专家结果；本地复制由发送函数负责。
 */
template <typename CommPolicy>
__aicore__ inline void CombineServerDedupTokenGroup(uint32_t tokenStart, uint32_t tokenCount, uint32_t n,
                                                    uint32_t groupIdx, uint32_t rankId, GM_ADDR gmm2OutAddr,
                                                    GM_ADDR metaInfoAddr, const Params& params, CommPolicy& comm,
                                                    LayeredCombineBatchState<CommPolicy>& batchState)
{
    const uint32_t rankCountsBytes = Ops::Base::CeilAlign(
        (static_cast<uint32_t>(params.tilingData->compute.epWorldSize) + 1U) * static_cast<uint32_t>(sizeof(int32_t)),
        static_cast<uint32_t>(ALIGN_32));
    int64_t offset = ALIGN_512 + rankCountsBytes;
    LocalTensor<int32_t> metaInfoTensor(TPosition::VECIN, offset, tokenCount * META_INFO_SIZE);
    offset += tokenCount * META_INFO_SIZE * sizeof(int32_t);
    // 紧接 metadata 准备整 token 搬运缓冲，当前阶段由本 Group 复用。
    LocalTensor<bfloat16_t> tokenTensor(TPosition::VECIN, offset, n);
    __gm__ int32_t* metaInfoGlobalTensor = nullptr;
    metaInfoGlobalTensor = reinterpret_cast<__gm__ int32_t*>(metaInfoAddr);
    PipeFence<PIPE_S, PIPE_MTE2, SYNC_EVENT_ID1>();
    CopyGmToUb(reinterpret_cast<__ubuf__ int32_t*>((metaInfoTensor).GetPhyAddr()), metaInfoGlobalTensor,
               (tokenCount * META_INFO_SIZE) * sizeof(int32_t));
    // 整批 metadata 搬入完成后，再逐 token 读取字段。
    PipeFence<PIPE_MTE2, PIPE_S, SYNC_EVENT_ID3>();
    for (uint32_t i = 0; i < tokenCount; i++) {
        GM_ADDR localSrcPtr = gmm2OutAddr + static_cast<uint64_t>(tokenStart + i) * n * sizeof(bfloat16_t);
        CombineSendTokenToRelay(i, n, rankId, metaInfoTensor, tokenTensor, params, localSrcPtr, comm, batchState);
    }
}

} // namespace MegaMoeImpl::CombineImpl
#endif
#endif
