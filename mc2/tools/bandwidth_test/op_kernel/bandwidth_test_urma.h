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
 * \file bandwidth_test_urma.h
 * \brief
 */

#ifndef BANDWIDTH_TEST_URMA_H
#define BANDWIDTH_TEST_URMA_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "kernel_tiling/kernel_tiling.h"
#include "bandwidth_test_tiling.h"
#include "adv_api/hccl/hccl.h"
#include "adv_api/hcomm/hcomm.h"
#include "../../../common/op_kernel/mc2_distribute_base.h"
#include "../../../common/op_kernel/mc2_kernel_utils.h"
#include "../../../common/op_kernel/mc2_kernel_context.h"

#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_v2_constant.h"

namespace BandwidthTestImpl {

using namespace AscendC;
using namespace Mc2Kernel;
using namespace Mc2Aclnn;

#define TemplateBandwidthTestUrmaTypeClass typename XType, typename YType
#define TemplateBandwidthTestUrmaTypeFunc XType, YType

template <typename XType, typename YType>
class BandwidthTestUrma {
public:
    __aicore__ inline BandwidthTestUrma(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId, GM_ADDR y, GM_ADDR receiveCnt,
                                GM_ADDR workspaceGM, TPipe* pipe, const BandwidthTestTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void StreamFromWindow();
    __aicore__ inline void SendWindowToRank(uint32_t rankId, GM_ADDR epochAddr);
    __aicore__ inline void RttLatencyTest();
    __aicore__ inline void SendToMoeExpert();
    __aicore__ inline void BeginBatch(uint32_t rankId);
    __aicore__ inline void DrainPending();
    __aicore__ inline void PrepareWrite(GM_ADDR dst, GM_ADDR src, uint32_t len, bool lastInBatch);
    __aicore__ inline void SetStatus();
    __aicore__ inline void WaitDispatch();
    __aicore__ inline void LocalWindowCopy();
    __aicore__ inline void BufferInit();
    __aicore__ inline void ProcessToken(GlobalTensor<XType>& outTokenGT, uint32_t tokenIndex);
    __aicore__ inline void SplitToCore(uint32_t curSendCnt, uint32_t curUseAivNum, uint32_t& startTokenId,
                                       uint32_t& endTokenId, uint32_t& sendTokenNum);

    // Get the data-area address of the given rank's communication window
    __aicore__ inline GM_ADDR GetWindAddrByRankId(const int32_t rankId)
    {
        return (GM_ADDR)context_->epHcclBuffer_[rankId] + STATE_SIZE + winDataSizeOffset_;
    }

    // Get the state-area address of the given rank's communication window
    __aicore__ inline GM_ADDR GetWindStateAddrByRankId(const int32_t rankId)
    {
        return (GM_ADDR)context_->epHcclBuffer_[rankId] + dataState_ * WIN_STATE_OFFSET;
    }

    TPipe* tpipe_{nullptr};
    GlobalTensor<XType> xGMTensor_;                               // Input data x
    GlobalTensor<int32_t> dstRankIdGMTensor_;                     // Expert ID (determines the destination rank)
    GlobalTensor<float> windowInStatusFp32Tensor_;                // Window state area (used for synchronization)
    LocalTensor<XType> xTmpTensor_;                               // Temporary token storage
    LocalTensor<int32_t> dstRankIdsTensor_;                       // Locally cached dst_rank_id array
    LocalTensor<int32_t> statusTensor_;                           // Status data
    LocalTensor<float> statusFp32Tensor_;                         // Status data (FP32 view)
    TBuf<> dstRankIdsBuf_;                                        // dst_rank_id buffer
    TBuf<> statusBuf_;                                            // Status buffer
    TBuf<> waitStatusBuf_;                                        // Wait-status buffer
    TBuf<> gatherMaskOutBuf_;                                     // Scratch buffer
    TBuf<> scalarBuf_;                                            // Scalar buffer
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> xQueue_; // Data queue

    // Global memory addresses
    GM_ADDR xGM_;           // GM address of input x (remote tokens' WriteNbi reads scattered directly from it)
    GM_ADDR yGM_;           // GM address of output y
    GM_ADDR receiveCntGM_;  // GM address of the receive count
    GM_ADDR statusSpaceGm_; // GM address of the status space
    GM_ADDR windowGM_;      // GM address of the local window

    // HCCL communication context
    __gm__ Mc2MoeContext* context_{nullptr};

    uint32_t axisBS_{0};              // Batch size (token count)
    uint32_t axisH_{0};               // Hidden size (feature dimension)
    uint32_t aivNum_{0};              // Total AIV core count
    uint32_t epWorldSize_{0};         // Total rank count
    int32_t epRankId_{0};             // Current rank ID
    int32_t mode_{0};                 // Mode: 0 = full flow, 1 = business send, 2 = direct Win streaming
    uint32_t aivId_{0};               // Current AIV core ID
    uint32_t globalBS_{0};            // Global max batch size
    uint32_t hOutSize_{0};            // Output hidden size in bytes
    uint32_t hAlignWinSize_{0};       // Window-aligned hidden size
    uint32_t hOutAlignUbSize_{0};     // UB-aligned hidden size
    uint32_t hAlignSize_{0};          // UB-aligned hidden size
    uint32_t startRankId_{0};         // First expert ID handled by this core
    uint32_t endRankId_{0};           // Last expert ID handled by this core
    uint32_t sendExpertNum_{0};       // Expert count handled by this core
    uint32_t dataState_{0};           // Data state (for double buffering)
    uint32_t totalUsedUB_{0};         // UB bytes used so far
    uint64_t winDataSizeOffset_{0};   // Window data-area offset
    uint64_t expertPerSizeOnWin_{0};  // Window space per expert
    uint32_t stateOffset_{0};         // State offset (32 bytes)
    uint32_t recStatusNumPerCore_{0}; // Rank count this core waits on
    uint32_t rscvStatusNum_{0};       // Total rank count to wait on
    uint32_t remainderRankNum_{0};    // Remaining ranks after distribution
    uint32_t startStatusIndex_{0};    // Starting status index
    uint32_t totalUbSize_{0};         // Total UB size
    uint64_t totalWinSizeEp_{0};      // Total window size
    Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    using HcommBatchHandle = AscendC::BatchHandle<AscendC::ChannelHandle>;
    TBuf<> batchBuf_;
    LocalTensor<uint8_t> batchTensor_;
    HcommBatchHandle batchHandle_{};
    uint64_t hcommHandle_[HCCL_MAX_RANK_SIZE];
    uint32_t batchCapacity_{0};
    uint32_t drainThreshold_{8192};
    uint32_t outstandingWrites_{0};
    uint32_t batchBufferBytes_{0};
    uint32_t preparedWrites_{0};
    float sumTarget_; // Status-sync target value (1.0)

    // Mode 2 uses separate slots inside the 1 MiB state area, outside the business status/ping-pong fields.
    static constexpr uint32_t STREAM_FLAG_STRIDE = 32;
    static constexpr uint32_t STREAM_FLAGS_OFFSET = 128 * 1024;
    static constexpr uint32_t STREAM_EPOCH_OFFSET = STREAM_FLAGS_OFFSET + HCCL_MAX_RANK_SIZE * STREAM_FLAG_STRIDE;
};

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId, GM_ADDR y, GM_ADDR receiveCnt, GM_ADDR workspaceGM, TPipe* pipe,
    const BandwidthTestTilingData* tilingData)
{
    tpipe_ = pipe;
    aivId_ = GetBlockIdx(); // Get the current core ID
    mode_ = tilingData->mode;
    epWorldSize_ = tilingData->worldSize;
    if (mode_ == 2 && aivId_ >= epWorldSize_) {
        return;
    }

    context_ = (__gm__ Mc2MoeContext*)context;

    // Read configuration from tiling
    axisBS_ = tilingData->maxBs;   // Token count
    axisH_ = tilingData->dataSize; // Hidden size
    aivNum_ = tilingData->aivNum;
    epRankId_ = context_->epRankId;
    hOutSize_ = axisH_ * sizeof(XType);
    batchBufferBytes_ = tilingData->batchBufferBytes;
    batchCapacity_ = tilingData->batchTokens;
    drainThreshold_ = tilingData->drainThreshold;
    // Direct Win streaming only needs communication parameters; its WQE buffer is allocated in Process.
    if (mode_ == 2) {
        return;
    }

    totalWinSizeEp_ = tilingData->totalWinSize;
    totalUbSize_ = static_cast<uint32_t>(tilingData->totalUbSize);
    globalBS_ = tilingData->maxBs * epWorldSize_;

    // Initialize window state
    TBuf<> dataStateBuf;
    tpipe_->InitBuffer(dataStateBuf, UB_ALIGN);
    statusSpaceGm_ = (GM_ADDR)(context_->epHcclBuffer_[epRankId_]);
    GlobalTensor<uint32_t> selfDataStatusGMTensor;
    selfDataStatusGMTensor.SetGlobalBuffer(
        (__gm__ uint32_t*)(statusSpaceGm_ + DISPATCH_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN));
    // Only the ping-pong bit is needed by this benchmark; omit generic operator DFX bookkeeping.
    LocalTensor<uint32_t> dataStateTensor = dataStateBuf.Get<uint32_t>();
    DataCopyExtParams winStateCopyParams{1U, static_cast<uint32_t>(UB_ALIGN), 0U, 0U, 0U};
    DataCopyPadExtParams<uint32_t> winStatePadParams{false, 0, 0, 0};
    DataCopyPad(dataStateTensor, selfDataStatusGMTensor, winStateCopyParams, winStatePadParams);
    SyncFunc<HardEvent::MTE2_S>();
    dataState_ = dataStateTensor.GetValue(ZERONE_STATE_POS);
    dataStateTensor.SetValue(ZERONE_STATE_POS, dataState_ == 0 ? 1 : 0);
    SyncFunc<HardEvent::S_MTE3>();
    DataCopyPad(selfDataStatusGMTensor, dataStateTensor, winStateCopyParams);

    // Set up global tensors
    xGM_ = x;
    xGMTensor_.SetGlobalBuffer((__gm__ XType*)x);
    dstRankIdGMTensor_.SetGlobalBuffer((__gm__ int32_t*)dstRankId);

    yGM_ = y;
    receiveCntGM_ = receiveCnt;

    // Compute alignment parameters
    hAlignSize_ = Ceil(axisH_ * sizeof(XType), UB_ALIGN) * UB_ALIGN;     // 32-byte UB alignment
    hAlignWinSize_ = Ceil(hAlignSize_, WIN_ADDR_ALIGN) * WIN_ADDR_ALIGN; // 512-byte window alignment
    hOutAlignUbSize_ = hAlignSize_;

    // Per-rank window space = global_bs / world_size * aligned hidden size
    uint32_t axisMaxBS = globalBS_ / epWorldSize_;
    expertPerSizeOnWin_ = static_cast<uint64_t>(axisMaxBS) * hAlignWinSize_;

    // Distribute status-wait tasks
    // Distribute the status-wait tasks of world_size ranks across the AIV cores
    stateOffset_ = 32UL; // 32 bytes
    rscvStatusNum_ = epWorldSize_;
    recStatusNumPerCore_ = rscvStatusNum_ / aivNum_;
    remainderRankNum_ = rscvStatusNum_ % aivNum_;
    startStatusIndex_ = recStatusNumPerCore_ * aivId_;
    if (aivId_ < remainderRankNum_) {
        recStatusNumPerCore_ += 1;
        startStatusIndex_ += aivId_;
    } else {
        startStatusIndex_ += remainderRankNum_;
    }

    // Initialize the status buffer
    uint32_t statusBufCntAlign = Ceil(Ceil(epWorldSize_, aivNum_), 8) * 8;
    uint32_t statusBufSize = statusBufCntAlign * UB_ALIGN;
    tpipe_->InitBuffer(statusBuf_, statusBufSize);
    statusTensor_ = statusBuf_.Get<int32_t>();
    Duplicate<int32_t>(statusTensor_, 0, statusBufCntAlign * 8);
    statusSpaceGm_ = GetWindStateAddrByRankId(epRankId_);

    // Initialize the state to 1.0f (0x3F800000) for status synchronization
    sumTarget_ = static_cast<float>(1.0);
    uint64_t mask[2] = {0x101010101010101, 0};
    PipeBarrier<PIPE_V>();
    Duplicate<int32_t>(statusTensor_, 0x3F800000, mask, statusBufCntAlign / 8, 1, 8);

    // Compute the window data-area offset
    // The send source reads x GM directly (URMA local sources need not live in a registered Win); no
    // max_bs staging area is needed inside the window, each data half is the receive area
    winDataSizeOffset_ = dataState_ * (totalWinSizeEp_ / 2);
    windowGM_ = GetWindAddrByRankId(epRankId_);
    windowInStatusFp32Tensor_.SetGlobalBuffer((__gm__ float*)(statusSpaceGm_));
    windowInStatusFp32Tensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    // Initialize other buffers
    uint32_t rankIdBufferBytes = batchBufferBytes_ / BandwidthTestTiling::URMA_WQE_BYTES * sizeof(int32_t);
    rankIdBufferBytes = Ceil(rankIdBufferBytes, UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(dstRankIdsBuf_, rankIdBufferBytes);
    dstRankIdsTensor_ = dstRankIdsBuf_.Get<int32_t>();
    // ProcessToken waits for MTE3 before freeing the row, so the next token can reuse the same UB.
    // Business sends route only local tokens (destination = this rank) through this MTE path; remote
    // tokens are sent by WriteNbi reading x GM directly
    tpipe_->InitBuffer(xQueue_, BUFFER_SINGLE, hOutAlignUbSize_);
    tpipe_->InitBuffer(batchBuf_, batchBufferBytes_);
    batchTensor_ = batchBuf_.Get<uint8_t>();
    SplitToCore(epWorldSize_, aivNum_, startRankId_, endRankId_, sendExpertNum_);
    for (uint32_t rankId = startRankId_; rankId < endRankId_; ++rankId) {
        if (rankId != static_cast<uint32_t>(epRankId_)) {
            uint32_t channelIndex = rankId < static_cast<uint32_t>(epRankId_) ? rankId : rankId - 1;
            hcommHandle_[rankId] = context_->hcommHandle_[channelIndex];
        }
    }
    if (mode_ == 5) {
        // RTT mode: only AIV 0 sends, but the peer (next rank in the ring) may fall outside this core's
        // shard, so fill in every remote channel handle
        for (uint32_t rankId = 0; rankId < epWorldSize_; ++rankId) {
            if (rankId != static_cast<uint32_t>(epRankId_)) {
                uint32_t channelIndex = rankId < static_cast<uint32_t>(epRankId_) ? rankId : rankId - 1;
                hcommHandle_[rankId] = context_->hcommHandle_[channelIndex];
            }
        }
    }
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::SplitToCore(
    uint32_t curSendCnt, uint32_t curUseAivNum, uint32_t& startTokenId, uint32_t& endTokenId, uint32_t& sendTokenNum)
{
    sendTokenNum = curSendCnt / curUseAivNum;               // Tokens each AIV sends
    uint32_t remainderTokenNum = curSendCnt % curUseAivNum; // Remainder
    uint32_t newAivId = aivId_;
    startTokenId = sendTokenNum * newAivId; // Start index of each AIV's token range
    if (newAivId < remainderTokenNum) {     // The first remainderTokenNum AIVs send one extra item
        sendTokenNum += 1;
        startTokenId += newAivId;
    } else {
        startTokenId += remainderTokenNum;
    }
    endTokenId = startTokenId + sendTokenNum;
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::ProcessToken(
    GlobalTensor<XType>& outTokenGT, uint32_t tokenIndex)
{
    // Handle a single token:
    // 1. Read the token data from the input GM into UB
    // 2. Write the token data to the destination rank's window

    DataCopyPadParams padParams = {true, 0, 0, 0};
    DataCopyParams xCopyParams = {1U, static_cast<uint16_t>(axisH_ * sizeof(XType)), 0U, 0U};
    DataCopyParams hCommuCopyOutParams = {1U, static_cast<uint16_t>(hAlignSize_), 0U, 0U};

    // Read the token from GM into UB
    xTmpTensor_ = xQueue_.AllocTensor<XType>();
    DataCopyPad(xTmpTensor_, xGMTensor_[static_cast<uint64_t>(tokenIndex) * axisH_], xCopyParams, padParams);
    xQueue_.EnQue(xTmpTensor_);
    xTmpTensor_ = xQueue_.DeQue<XType>();
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    // Write to the destination rank's window
    DataCopyPad(outTokenGT, xTmpTensor_, hCommuCopyOutParams);
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    xQueue_.FreeTensor<XType>(xTmpTensor_);
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::BeginBatch(uint32_t rankId)
{
    uint64_t channel = hcommHandle_[rankId];
    hcomm_.Lock(channel);
    preparedWrites_ = 0;
    outstandingWrites_ = 0;
    batchHandle_ = hcomm_.MakeBatchHandle(channel, batchTensor_, batchCapacity_ * BandwidthTestTiling::URMA_WQE_BYTES,
                                          reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[rankId]));
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::PrepareWrite(GM_ADDR dst, GM_ADDR src,
                                                                                          uint32_t len,
                                                                                          bool lastInBatch)
{
    if (preparedWrites_ == 0) {
        // Business routing discovers the tail while scanning IDs; reserve a full batch until the last WQE is known.
        uint32_t nextBatch = lastInBatch ? 1U : batchCapacity_;
        if (outstandingWrites_ > drainThreshold_ - nextBatch) {
            DrainPending();
        }
    }
    ++preparedWrites_;
    hcomm_.WriteNbi(batchHandle_, dst, src, len);
    bool commit = lastInBatch || preparedWrites_ == batchCapacity_;
    if (!commit) {
        return;
    }
    hcomm_.BatchCommit(batchHandle_);
    outstandingWrites_ += preparedWrites_;
    preparedWrites_ = 0;
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::DrainPending()
{
    if (outstandingWrites_ != 0) {
        hcomm_.Drain(batchHandle_);
        outstandingWrites_ = 0;
    }
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::SendToMoeExpert()
{
    // Mirrors the business moe_ep_dispatch data path: remote tokens' WriteNbi sources are filled with the
    // x GM row addresses directly (URMA local sources need no staging; the remote destination is the peer's
    // registered Win); local tokens (destination = this rank) still go through MTE (x -> UB -> local window
    // receive slot, GM->GM must transit through UB). The batching/Drain mechanism is unchanged
    // (batchCapacity_ WQEs per BatchCommit, the tail identified by "delaying one WQE"); each destination
    // rank is owned by a single core (SplitToCore sharding)
    GlobalTensor<XType> dstWinGMTensor;
    SyncFunc<HardEvent::V_S>();
    for (uint32_t rankId = startRankId_; rankId < endRankId_; ++rankId) {
        bool isRemote = rankId != static_cast<uint32_t>(epRankId_);
        if (isRemote) {
            BeginBatch(rankId);
        }
        uint32_t curExpertCnt = 0;
        GM_ADDR lastRemoteAddr = nullptr;
        GM_ADDR lastSrcAddr = nullptr;
        for (uint32_t chunkStart = 0; chunkStart < axisBS_;) {
            uint32_t chunkTokens = axisBS_ - chunkStart;
            chunkTokens = chunkTokens < batchCapacity_ ? chunkTokens : batchCapacity_;
            DataCopyExtParams idCopyParams{1U, static_cast<uint32_t>(chunkTokens * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> idPadParams{false, 0U, 0U, 0U};
            SyncFunc<HardEvent::S_MTE2>();
            DataCopyPad(dstRankIdsTensor_, dstRankIdGMTensor_[chunkStart], idCopyParams, idPadParams);
            SyncFunc<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < chunkTokens; ++i) {
                if (dstRankIdsTensor_(i) != static_cast<int32_t>(rankId)) {
                    continue;
                }
                // Delay one WQE to identify the final commit and Drain without a full-BS pre-count.
                if (isRemote && curExpertCnt != 0) {
                    PrepareWrite(lastRemoteAddr, lastSrcAddr, hOutSize_, false);
                }
                uint32_t tokenIndex = chunkStart + i;
                GM_ADDR remoteAddr = GetWindAddrByRankId(rankId) + epRankId_ * expertPerSizeOnWin_ +
                                     static_cast<uint64_t>(curExpertCnt) * hAlignWinSize_;
                if (isRemote) {
                    // Remote token: the WriteNbi source reads the x GM row address directly, no UB/staging transit
                    lastRemoteAddr = remoteAddr;
                    lastSrcAddr = xGM_ + static_cast<uint64_t>(tokenIndex) * hOutSize_;
                } else {
                    // Local token: MTE writes into this window's receive slot
                    dstWinGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(remoteAddr));
                    dstWinGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    ProcessToken(dstWinGMTensor, tokenIndex);
                }
                ++curExpertCnt;
            }
            chunkStart += chunkTokens;
        }
        statusTensor_((rankId - startRankId_) * 8 + 1) = curExpertCnt;
        if (isRemote) {
            if (curExpertCnt != 0) {
                PrepareWrite(lastRemoteAddr, lastSrcAddr, hOutSize_, true);
            }
            DrainPending();
            hcomm_.Unlock(hcommHandle_[rankId]);
        }
    }
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::SetStatus()
{
    // SendToMoeExpert has accumulated counts, including zero-token destinations.
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    SyncAll<true>(); // Wait for all cores to finish counting
    if (startRankId_ >= epWorldSize_) {
        return;
    }

    // Write status into the destination ranks' state areas
    // Write location: destination rank's state area + this rank's offset
    GlobalTensor<int32_t> rankGMTensor;
    for (uint32_t rankId = startRankId_; rankId < endRankId_; ++rankId) {
        GM_ADDR remoteAddr = GetWindStateAddrByRankId(rankId) + epRankId_ * stateOffset_;
        GM_ADDR localAddr = statusSpaceGm_ + (epWorldSize_ + rankId) * stateOffset_;
        bool isRemote = rankId != static_cast<uint32_t>(epRankId_);
        rankGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isRemote ? localAddr : remoteAddr));
        rankGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        SyncFunc<HardEvent::S_MTE3>();
        DataCopyPad(rankGMTensor, statusTensor_[(rankId - startRankId_) * 8],
                    DataCopyExtParams{1U, static_cast<uint32_t>(8 * sizeof(int32_t)), 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE3_S>();
        if (isRemote) {
            // Rebind once for this phase under the lock: shared SQ cursors may have changed after data sending.
            BeginBatch(rankId);
            PrepareWrite(remoteAddr + sizeof(int32_t), localAddr + sizeof(int32_t), sizeof(int32_t), true);
            PrepareWrite(remoteAddr, localAddr, sizeof(int32_t), true);
            DrainPending();
            hcomm_.Unlock(hcommHandle_[rankId]);
        }
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::BufferInit()
{
    // Re-initialize buffers for the WaitDispatch stage
    tpipe_->Reset();
    totalUsedUB_ = 0U;
    // WaitDispatch clears flags in groups of eight 32-byte status blocks.
    uint32_t waitStatusBufSize = Ceil(recStatusNumPerCore_, 8) * 8 * UB_ALIGN;
    waitStatusBufSize = waitStatusBufSize > 256 ? waitStatusBufSize : 256;
    tpipe_->InitBuffer(waitStatusBuf_, waitStatusBufSize);
    totalUsedUB_ += waitStatusBufSize;
    uint64_t recvWinBlockNumSpace = epWorldSize_ * sizeof(float);
    uint64_t recStatusNumPerCoreSpace = Ceil(recStatusNumPerCore_ * sizeof(float), UB_ALIGN) * UB_ALIGN;
    uint64_t gatherMaskOutSize =
        (recStatusNumPerCoreSpace > recvWinBlockNumSpace) ? recStatusNumPerCoreSpace : recvWinBlockNumSpace;
    gatherMaskOutSize = Ceil(gatherMaskOutSize, UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(gatherMaskOutBuf_, gatherMaskOutSize);
    totalUsedUB_ += gatherMaskOutSize;

    tpipe_->InitBuffer(scalarBuf_, UB_ALIGN * 2);
    totalUsedUB_ += UB_ALIGN * 2;
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::WaitDispatch()
{
    // Wait for all ranks to finish sending data.
    // Poll the state area until every rank's status flag becomes 1.0f.

    BufferInit();
    startRankId_ = startStatusIndex_;
    endRankId_ = startRankId_ + recStatusNumPerCore_;
    sendExpertNum_ = recStatusNumPerCore_;

    // Return directly if this core has no ranks to wait on
    if (unlikely(startStatusIndex_ >= rscvStatusNum_)) {
        SyncAll<true>();
        return;
    }

    LocalTensor<float> statusSumOutTensor = scalarBuf_.GetWithOffset<float>(UB_ALIGN / sizeof(float), UB_ALIGN);
    statusFp32Tensor_ = waitStatusBuf_.Get<float>();
    float compareTarget = sumTarget_ * recStatusNumPerCore_; // Target = 1.0 * number of waited ranks
    float sumOfFlag = static_cast<float>(-1.0);

    DataCopyExtParams intriParams{1U, static_cast<uint32_t>(recStatusNumPerCore_ * UB_ALIGN), 0U, 0U, 0U};
    DataCopyPadExtParams<float> intriPadParams{false, 0, 0, 0};

    // Poll for status
    SyncFunc<AscendC::HardEvent::S_V>();
    while (sumOfFlag != compareTarget) {
        // Read the flag values from the state area
        SyncFunc<AscendC::HardEvent::S_MTE2>();
        DataCopyPad(statusFp32Tensor_, windowInStatusFp32Tensor_[startStatusIndex_ * stateOffset_ / sizeof(float)],
                    intriParams, intriPadParams);
        SyncFunc<AscendC::HardEvent::MTE2_V>();

        // Sum all flags
        ReduceSum(statusSumOutTensor, statusFp32Tensor_, gatherMaskOutBuf_.Get<float>(), 1, recStatusNumPerCore_, 1);
        SyncFunc<AscendC::HardEvent::V_S>();
        sumOfFlag = statusSumOutTensor.GetValue(0);
    }

    // Clear the state area for the next communication round
    DataCopyExtParams intriOutParams{1U, static_cast<uint32_t>(recStatusNumPerCore_ * UB_ALIGN), 0U, 0U, 0U};
    uint64_t duplicateMask[2] = {0x101010101010101, 0};
    LocalTensor<int32_t> cleanStateTensor = waitStatusBuf_.Get<int32_t>();
    SyncFunc<AscendC::HardEvent::S_V>();
    Duplicate<int32_t>(cleanStateTensor, 0, duplicateMask, Ceil(recStatusNumPerCore_, 8), 1, 8);
    SyncFunc<AscendC::HardEvent::V_MTE3>();
    DataCopyPad(windowInStatusFp32Tensor_[startStatusIndex_ * stateOffset_ / sizeof(float)],
                cleanStateTensor.ReinterpretCast<float>(), intriOutParams);
    SyncFunc<AscendC::HardEvent::MTE3_S>();

    SyncAll<true>(); // Wait for all cores to finish
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::LocalWindowCopy()
{
    // Read received data from the local window and copy it to the output tensor.
    // Output layout: y[rank_id * max_bs * hidden : (rank_id+1) * max_bs * hidden] = data from that rank.

    if (startRankId_ >= rscvStatusNum_) {
        return;
    }

    // Read status data
    TBuf<> localStatusBuf;
    // The state area holds world_size status blocks of 8 int32 (32B) each
    const uint32_t statusCopySize = epWorldSize_ * UB_ALIGN;
    tpipe_->InitBuffer(localStatusBuf, statusCopySize);
    totalUsedUB_ += statusCopySize;
    // Get the status tensor (int32 view)
    LocalTensor<int32_t> localStatusTensor = localStatusBuf.Get<int32_t>();

    // Read all statuses from the window state area
    GlobalTensor<int32_t> srcStatus = windowInStatusFp32Tensor_.ReinterpretCast<int32_t>();
    DataCopyExtParams statusCopyParams{1U, static_cast<uint32_t>(epWorldSize_ * UB_ALIGN), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> statusReadPadParams{false, 0, 0, 0};
    DataCopyPad(localStatusTensor, srcStatus, statusCopyParams, statusReadPadParams);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    // Prefix sum: total tokens received by all cores before this core
    uint32_t preCnt = 0;
    for (uint32_t i = 0; i < startRankId_; i++) {
        uint32_t value = localStatusTensor(i * 8 + 1);
        preCnt += value; // Token counts are stored at index 1
    }

    for (uint32_t idx = startRankId_; idx < endRankId_; idx++) {
        // Take only the token count (index 1)
        uint32_t receiveCount = localStatusTensor(idx * 8 + 1);
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(receiveCntGM_) + idx, receiveCount);
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();

    uint32_t hOutElemCount = hOutSize_ / sizeof(XType);
    DataCopyPadParams padParams = {false, 0U, 0U, 0U};
    DataCopyExtParams dataCopyOutParams{1U, static_cast<uint32_t>(sendExpertNum_ * sizeof(int32_t)), 0U, 0U, 0U};

    // Initialize the data-copy queue
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> tripleQueue;
    uint32_t leftUBSize = ((totalUbSize_ - totalUsedUB_) / UB_ALIGN) * UB_ALIGN;
    uint32_t dataSize = (leftUBSize / BUFFER_NUM / UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(tripleQueue, BUFFER_NUM, dataSize);

    uint32_t countPerDataSize = dataSize / hOutAlignUbSize_; // Tokens per copy round
    if (countPerDataSize == 0) {
        countPerDataSize = 1;
    }
    uint32_t beginIdx = preCnt;

    // Iterate ranks: copy window data to the output
    for (uint32_t index = startRankId_; index < endRankId_; index++) {
        uint32_t i = index - startRankId_;
        uint32_t count = localStatusTensor(index * 8 + 1); // Token count received from this rank

        // Start address of this rank's data in the window
        GM_ADDR wAddr = (__gm__ uint8_t*)(windowGM_) + index * expertPerSizeOnWin_;
        GlobalTensor<YType> tokGlobal;
        GlobalTensor<YType> yOutGlobal;
        tokGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        // Copy data in batches
        uint32_t loopTimes = Ceil(count, countPerDataSize);
        uint32_t lastTimeCount = count - countPerDataSize * (loopTimes - 1);
        for (uint32_t loopIdx = 0; loopIdx < loopTimes; loopIdx++) {
            uint32_t tokenCopiedNumThisExpert = countPerDataSize * loopIdx;
            tokGlobal.SetGlobalBuffer(
                (__gm__ YType*)(wAddr + static_cast<uint64_t>(tokenCopiedNumThisExpert) * hAlignWinSize_));

            uint16_t blockCount = static_cast<uint16_t>(((loopIdx < loopTimes - 1) ? countPerDataSize : lastTimeCount));
            DataCopyExtParams dataCopyParamsTokGlobal{blockCount, hOutAlignUbSize_, hAlignWinSize_ - hOutAlignUbSize_,
                                                      0U, 0U};
            DataCopyPadExtParams<YType> readWindowPadParams{false, 0, 0, 0};

            // Read from the window into UB
            LocalTensor<YType> tripleLocal = tripleQueue.AllocTensor<YType>();
            DataCopyPad(tripleLocal, tokGlobal, dataCopyParamsTokGlobal, readWindowPadParams);
            tripleQueue.EnQue(tripleLocal);
            tripleLocal = tripleQueue.DeQue<YType>();

            // Write from UB to the output tensor
            yOutGlobal.SetGlobalBuffer(
                (__gm__ YType*)(yGM_ + (static_cast<uint64_t>(beginIdx) + tokenCopiedNumThisExpert) * hOutSize_));
            uint32_t srcStrideY = (hOutAlignUbSize_ - hOutSize_) / UB_ALIGN;
            DataCopyExtParams dataCopyParamsY{blockCount, hOutSize_, srcStrideY, 0U, 0U};
            DataCopyPad(yOutGlobal, tripleLocal, dataCopyParamsY);
            tripleQueue.FreeTensor(tripleLocal);
        }
        beginIdx += count;
    }
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::SendWindowToRank(uint32_t rankId,
                                                                                              GM_ADDR epochAddr)
{
    uint32_t channelIndex = rankId < static_cast<uint32_t>(epRankId_) ? rankId : rankId - 1;
    ChannelHandle channel = context_->hcommHandle_[channelIndex];
    hcomm_.Lock(channel);
    GM_ADDR remoteWin = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[rankId]);
    auto handle = hcomm_.MakeBatchHandle(channel, batchTensor_, batchBufferBytes_, remoteWin, windowGM_);
    uint32_t remaining = axisBS_ / epWorldSize_;
    uint64_t peerBytes = static_cast<uint64_t>(remaining) * hOutSize_;
    uint64_t sourceBytes = static_cast<uint64_t>(axisBS_) * hOutSize_;
    GM_ADDR src = windowGM_ + STATE_SIZE + rankId * peerBytes;
    // All sources overwrite the same receive block at the original token index.
    GM_ADDR dst = remoteWin + STATE_SIZE + sourceBytes + rankId * peerBytes;
    uint32_t outstanding = 0;
    while (remaining != 0) {
        uint32_t count = remaining < batchCapacity_ ? remaining : batchCapacity_;
        bool includesFlag = remaining == count && count < batchCapacity_;
        uint32_t nextBatch = count + (includesFlag ? 1U : 0U);
        if (outstanding > drainThreshold_ - nextBatch) {
            hcomm_.Drain(handle);
            outstanding = 0;
        }
        remaining -= count;
        for (uint32_t i = 0; i < count; ++i) {
            hcomm_.WriteNbi(handle, dst, src, hOutSize_);
            src += hOutSize_;
            dst += hOutSize_;
        }
        // Reserve the flag with a partial tail before staging either request.
        if (includesFlag) {
            break;
        }
        hcomm_.BatchCommit(handle);
        outstanding += count;
    }
    if (outstanding == drainThreshold_) {
        hcomm_.Drain(handle);
    }
    // The SDK default fence orders the flag after payload completion; one Drain completes both.
    hcomm_.WriteNbi(handle, remoteWin + STREAM_FLAGS_OFFSET + epRankId_ * STREAM_FLAG_STRIDE, epochAddr,
                    sizeof(uint32_t));
    hcomm_.BatchCommit(handle);
    hcomm_.Drain(handle);
    hcomm_.Unlock(channel);
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::StreamFromWindow()
{
    if (aivId_ >= epWorldSize_ || (aivId_ == static_cast<uint32_t>(epRankId_) && aivId_ + aivNum_ >= epWorldSize_)) {
        return;
    }
    tpipe_->InitBuffer(batchBuf_, batchBufferBytes_);
    batchTensor_ = batchBuf_.Get<uint8_t>();
    windowGM_ = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[epRankId_]);
    auto epochAddr = reinterpret_cast<__gm__ uint32_t*>(windowGM_ + STREAM_EPOCH_OFFSET + aivId_ * STREAM_FLAG_STRIDE);
    uint32_t epoch = ReadGmByPassDCache(epochAddr) + 1U;
    WriteGmByPassDCache(epochAddr, epoch);
    for (uint32_t rankId = aivId_; rankId < epWorldSize_; rankId += aivNum_) {
        if (rankId != static_cast<uint32_t>(epRankId_)) {
            SendWindowToRank(rankId, reinterpret_cast<GM_ADDR>(epochAddr));
        }
    }
    for (uint32_t rankId = aivId_; rankId < epWorldSize_; rankId += aivNum_) {
        if (rankId != static_cast<uint32_t>(epRankId_)) {
            auto flag =
                reinterpret_cast<__gm__ uint32_t*>(windowGM_ + STREAM_FLAGS_OFFSET + rankId * STREAM_FLAG_STRIDE);
            // A fast peer may already publish the next round. Modular comparison also handles wraparound.
            while (static_cast<int32_t>(ReadGmByPassDCache(flag) - epoch) < 0) {
            }
        }
    }
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::RttLatencyTest()
{
    // RTT latency measurement (diagnostic, mode=5): a single URMA remote window write; the timed interval
    // runs from WriteNbi issue to Drain returning (including BatchCommit), excluding Lock/MakeBatchHandle
    // channel setup. Only AIV 0 executes. Results go into the first 12 bytes of y: [0..1] = raw cycles
    // (uint64), [2] = bytes per write (hOutSize_)
    if (aivId_ != 0 || epWorldSize_ < 2) {
        return;
    }

    // Timed region: WriteNbi -> BatchCommit -> Drain completion; the source reads token 0 of x directly
    // (same shape as the business send; URMA local sources need not live in a registered Win)
    uint32_t dstRank = (static_cast<uint32_t>(epRankId_) + 1U) % epWorldSize_;
    uint64_t channel = hcommHandle_[dstRank];
    GM_ADDR remoteWin = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[dstRank]);
    GM_ADDR remoteAddr = GetWindAddrByRankId(static_cast<int32_t>(dstRank)) + epRankId_ * expertPerSizeOnWin_;

    hcomm_.Lock(channel);
    auto handle = hcomm_.MakeBatchHandle(channel, batchTensor_, batchBufferBytes_, remoteWin);
    uint64_t startCycle = static_cast<uint64_t>(GetSystemCycle());
    hcomm_.WriteNbi(handle, remoteAddr, xGM_, hOutSize_);
    hcomm_.BatchCommit(handle);
    hcomm_.Drain(handle);
    uint64_t endCycle = static_cast<uint64_t>(GetSystemCycle());
    uint64_t rttCycles = endCycle - startCycle;
    hcomm_.Unlock(channel);

    // Write results to y
    __gm__ uint32_t* resultPtr = reinterpret_cast<__gm__ uint32_t*>(yGM_);
    WriteGmByPassDCache(resultPtr, static_cast<uint32_t>(rttCycles & 0xFFFFFFFFUL));
    WriteGmByPassDCache(resultPtr + 1, static_cast<uint32_t>(rttCycles >> 32U));
    WriteGmByPassDCache(resultPtr + 2, hOutSize_);
}

template <TemplateBandwidthTestUrmaTypeClass>
__aicore__ inline void BandwidthTestUrma<TemplateBandwidthTestUrmaTypeFunc>::Process()
{
    // Main processing function.
    // mode=0: full flow (send + sync + receive)
    // mode=1: business send mode (send + sync, output not collected; for bandwidth tests)
    // mode=2: stream directly from the Win in batches, wait for completion, no business data moved or checked
    // mode=5: RTT latency measurement (single WriteNbi remote write, WriteNbi issue to Drain completion)
    if ASCEND_IS_AIV {
        if (mode_ == 5) {
            RttLatencyTest();
        } else if (mode_ == 0) {
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
            LocalWindowCopy();
        } else if (mode_ == 1) {
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
        } else if (mode_ == 2) {
            StreamFromWindow();
        }
    }
}

#undef TemplateBandwidthTestUrmaTypeClass
#undef TemplateBandwidthTestUrmaTypeFunc

} // namespace BandwidthTestImpl
#endif // BANDWIDTH_TEST_URMA_H
