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
 * \file bandwidth_test_urma_shared_jetty.h
 * \brief
 */

#ifndef BANDWIDTH_TEST_URMA_SHARED_JETTY_H
#define BANDWIDTH_TEST_URMA_SHARED_JETTY_H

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

#define TemplateBandwidthTestTypeClass typename XType, typename YType
#define TemplateBandwidthTestTypeFunc XType, YType

// Wire layout matches the operator-local Torch context builder.
struct SharedJettyContext {
    uint32_t epRankId;
    uint32_t sharedJettyNum;
    uint64_t bufferSize;
    uint64_t epHcclBuffer_[1024];
    uint64_t sharedJettyHandle_[1024];
};

template <TemplateBandwidthTestTypeClass>
class BandwidthTestUrmaSharedJetty {
public:
    __aicore__ inline BandwidthTestUrmaSharedJetty(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId, GM_ADDR y, GM_ADDR receiveCnt,
                                GM_ADDR workspaceGM, TPipe* pipe, const BandwidthTestTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void StreamFromWindow();
    __aicore__ inline void SendWindowToRank(uint32_t rankId, GM_ADDR epochAddr);
    __aicore__ inline void SendToMoeExpert();
    __aicore__ inline void BeginBatch(uint32_t rankId);
    __aicore__ inline void DrainPending();
    __aicore__ inline void PrepareWrite(GM_ADDR dst, GM_ADDR src, uint32_t len, uint32_t remainingWrites);
    __aicore__ inline void SetStatus();
    __aicore__ inline void WaitDispatch();
    __aicore__ inline void LocalWindowCopy();
    __aicore__ inline void BufferInit();
    __aicore__ inline void ProcessToken(GlobalTensor<XType>& outTokenGT, uint32_t tokenIndex);
    __aicore__ inline void SplitToCore(uint32_t itemCount, uint32_t coreCount, uint32_t& startIndex,
                                       uint32_t& endIndex);
    __aicore__ inline uint32_t RemoteRankForJetty(uint32_t jettyId)
    {
        return jettyId < static_cast<uint32_t>(epRankId_) ? jettyId : jettyId + 1;
    }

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
    GM_ADDR yGM_;           // GM address of output y
    GM_ADDR receiveCntGM_;  // GM address of the receive count
    GM_ADDR statusSpaceGm_; // GM address of the status space
    GM_ADDR windowGM_;      // GM address of the local window

    // HCCL communication context
    __gm__ SharedJettyContext* context_{nullptr};

    uint32_t axisBS_{0};              // Batch size (token count)
    uint32_t axisH_{0};               // Hidden size (feature dimension)
    uint32_t aivNum_{0};              // Total AIV core count
    uint32_t sharedJettyNum_{0};      // Shared jetty count, also the number of sending cores
    uint32_t epWorldSize_{0};         // Total rank count
    int32_t epRankId_{0};             // Current rank ID
    int32_t mode_{0};                 // Mode: 0/1 = business path, 2/3/4 = Win streaming
    uint32_t aivId_{0};               // Current AIV core ID
    uint32_t globalBS_{0};            // Global max batch size
    uint32_t hOutSize_{0};            // Output hidden size in bytes
    uint32_t hAlignWinSize_{0};       // Window-aligned hidden size
    uint32_t hOutAlignUbSize_{0};     // UB-aligned hidden size
    uint32_t hAlignSize_{0};          // UB-aligned hidden size
    uint32_t startRankId_{0};         // First expert ID handled by this core
    uint32_t endRankId_{0};           // Last expert ID handled by this core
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
    using HcommBatchHandle = AscendC::BatchHandle<AscendC::MultiChannelHandle>;
    TBuf<> batchBuf_;
    LocalTensor<uint8_t> batchTensor_;
    HcommBatchHandle batchHandle_{};
    uint32_t batchRankId_{0};
    uint32_t startTokenId_{0};
    uint32_t endTokenId_{0};
    uint32_t countStride_{0};
    GM_ADDR countsGM_{nullptr};
    TBuf<> countsBuf_;
    LocalTensor<uint32_t> countsTensor_;
    __aicore__ inline void CountTokens();
    __aicore__ inline uint32_t GetCoreCount(uint32_t core, uint32_t rankId)
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(countsGM_) + core * countStride_ + rankId);
    }
    uint32_t batchCapacity_{0};
    uint32_t batchBufferBytes_{0};
    uint32_t preparedWrites_{0};
    uint32_t outstandingWrites_{0};
    uint32_t drainThreshold_{8192};
    uint32_t peersPerJetty_{0};
    bool batchInitialized_{false};
    float sumTarget_; // Status-sync target value (1.0)

    // Win streaming modes use separate slots inside the 1 MiB state area, outside the business fields.
    static constexpr uint32_t STREAM_FLAG_STRIDE = 32;
    static constexpr uint32_t STREAM_FLAGS_OFFSET = 128 * 1024;
    static constexpr uint32_t STREAM_EPOCH_OFFSET =
        STREAM_FLAGS_OFFSET + BandwidthTestTiling::URMA_MAX_SHARED_JETTYS * HCCL_MAX_RANK_SIZE * sizeof(uint32_t);
};

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId, GM_ADDR y, GM_ADDR receiveCnt, GM_ADDR workspaceGM, TPipe* pipe,
    const BandwidthTestTilingData* tilingData)
{
    tpipe_ = pipe;
    aivId_ = GetBlockIdx(); // Get the current core ID
    mode_ = tilingData->mode;
    epWorldSize_ = tilingData->worldSize;

    context_ = (__gm__ SharedJettyContext*)context;

    // Read configuration from tiling
    axisBS_ = tilingData->maxBs;   // Token count
    axisH_ = tilingData->dataSize; // Hidden size
    aivNum_ = tilingData->aivNum;
    sharedJettyNum_ = tilingData->sharedJettyNum;
    epRankId_ = context_->epRankId;
    hOutSize_ = axisH_ * sizeof(XType);
    batchBufferBytes_ = tilingData->batchBufferBytes;
    batchCapacity_ = tilingData->batchTokens;
    drainThreshold_ = tilingData->drainThreshold;
    peersPerJetty_ = tilingData->peersPerJetty;
    // Direct Win streaming only needs communication parameters; its WQE buffer is allocated in Process.
    if (mode_ >= 2 && mode_ <= 4) {
        return;
    }

    totalWinSizeEp_ = tilingData->totalWinSize;
    totalUbSize_ = static_cast<uint32_t>(tilingData->totalUbSize);
    globalBS_ = tilingData->maxBs * epWorldSize_;

    // Initialize window state
    TBuf<> dataStateBuf;
    tpipe_->InitBuffer(dataStateBuf, UB_ALIGN);
    statusSpaceGm_ = (GM_ADDR)(context_->epHcclBuffer_[epRankId_]);
    GlobalTensor<uint32_t> sharedDataStatusGMTensor;
    sharedDataStatusGMTensor.SetGlobalBuffer((__gm__ uint32_t*)(statusSpaceGm_ + DISPATCH_STATE_WIN_OFFSET));
    sharedDataStatusGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    // A shared context may be called with a different tiling-selected AIV count. Core 0 advances one common
    // ping-pong bit so every launched core observes the same window half, including cores absent from a prior call.
    LocalTensor<uint32_t> dataStateTensor = dataStateBuf.Get<uint32_t>();
    DataCopyExtParams winStateCopyParams{1U, static_cast<uint32_t>(UB_ALIGN), 0U, 0U, 0U};
    DataCopyPadExtParams<uint32_t> winStatePadParams{false, 0, 0, 0};
    if (aivId_ == 0) {
        DataCopyPad(dataStateTensor, sharedDataStatusGMTensor, winStateCopyParams, winStatePadParams);
        SyncFunc<HardEvent::MTE2_S>();
        uint32_t currentState = dataStateTensor.GetValue(ZERONE_STATE_POS);
        dataStateTensor.SetValue(ZERONE_STATE_POS, currentState == 0 ? 1 : 0);
        SyncFunc<HardEvent::S_MTE3>();
        DataCopyPad(sharedDataStatusGMTensor, dataStateTensor, winStateCopyParams);
        SyncFunc<HardEvent::MTE3_S>();
    }
    SyncAll<true>();
    DataCopyPad(dataStateTensor, sharedDataStatusGMTensor, winStateCopyParams, winStatePadParams);
    SyncFunc<HardEvent::MTE2_S>();
    dataState_ = dataStateTensor.GetValue(ZERONE_STATE_POS) == 0 ? 1 : 0;

    // Set up global tensors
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
    uint32_t statusBufCntAlign = Ceil(Ceil(epWorldSize_, sharedJettyNum_), 8) * 8;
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
    uint64_t hSizeAlignCombine = Ceil(axisH_ * sizeof(XType), WIN_ADDR_ALIGN) * WIN_ADDR_ALIGN;
    winDataSizeOffset_ = dataState_ * (totalWinSizeEp_ / 2) + axisMaxBS * hSizeAlignCombine;
    windowGM_ = GetWindAddrByRankId(epRankId_);
    windowInStatusFp32Tensor_.SetGlobalBuffer((__gm__ float*)(statusSpaceGm_));
    windowInStatusFp32Tensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

    // Initialize other buffers
    uint32_t rankIdBufferBytes = batchBufferBytes_ / BandwidthTestTiling::URMA_WQE_BYTES * sizeof(int32_t);
    rankIdBufferBytes = Ceil(rankIdBufferBytes, UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(dstRankIdsBuf_, rankIdBufferBytes);
    dstRankIdsTensor_ = dstRankIdsBuf_.Get<int32_t>();
    // ProcessToken waits for MTE3 before freeing the row, so the next token can reuse the same UB.
    tpipe_->InitBuffer(xQueue_, BUFFER_SINGLE, hOutAlignUbSize_);
    tpipe_->InitBuffer(batchBuf_, batchBufferBytes_);
    batchTensor_ = batchBuf_.Get<uint8_t>();
    // The first sharedJettyNum cores each own one jetty and one complete-token BS slice.
    SplitToCore(axisBS_, sharedJettyNum_, startTokenId_, endTokenId_);
    SplitToCore(epWorldSize_, sharedJettyNum_, startRankId_, endRankId_);
    countStride_ = Ceil(epWorldSize_, 8) * 8;
    countsGM_ = GetUserWorkspace(workspaceGM);
    tpipe_->InitBuffer(countsBuf_, countStride_ * sizeof(uint32_t));
    countsTensor_ = countsBuf_.Get<uint32_t>();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::SplitToCore(uint32_t itemCount,
                                                                                                uint32_t coreCount,
                                                                                                uint32_t& startIndex,
                                                                                                uint32_t& endIndex)
{
    uint32_t itemsPerCore = itemCount / coreCount;
    uint32_t remainder = itemCount % coreCount;
    startIndex = itemsPerCore * aivId_ + (aivId_ < remainder ? aivId_ : remainder);
    endIndex = startIndex + itemsPerCore + (aivId_ < remainder ? 1 : 0);
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::ProcessToken(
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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::BeginBatch(uint32_t rankId)
{
    batchRankId_ = rankId;
    // Retain the shared queue cursor and outstanding count when selecting another peer.
    if (!batchInitialized_) {
        batchHandle_ =
            hcomm_.MakeBatchHandle(static_cast<AscendC::MultiChannelHandle>(context_->sharedJettyHandle_[aivId_]),
                                   batchTensor_, batchBufferBytes_);
        batchInitialized_ = true;
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::PrepareWrite(
    GM_ADDR dst, GM_ADDR src, uint32_t len, uint32_t remainingWrites)
{
    // remainingWrites includes this WQE and ends at the current payload/control boundary.
    if (preparedWrites_ == 0) {
        uint32_t nextBatch = remainingWrites < batchCapacity_ ? remainingWrites : batchCapacity_;
        // Drain before staging WQEs: only previously committed work may be waited on.
        if (outstandingWrites_ > drainThreshold_ - nextBatch) {
            DrainPending();
        }
    }
    uint32_t channelIndex = batchRankId_ < static_cast<uint32_t>(epRankId_) ? batchRankId_ : batchRankId_ - 1;
    auto& peerHandle = hcomm_.GetHandleRef(batchHandle_, channelIndex, dst);
    hcomm_.WriteNbi(peerHandle, dst, src, len);
    ++preparedWrites_;
    if (remainingWrites == 1 || preparedWrites_ == batchCapacity_) {
        hcomm_.BatchCommit(batchHandle_);
        outstandingWrites_ += preparedWrites_;
        preparedWrites_ = 0;
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::DrainPending()
{
    if (outstandingWrites_ != 0) {
        hcomm_.Drain(batchHandle_);
        outstandingWrites_ = 0;
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::CountTokens()
{
    Duplicate<uint32_t>(countsTensor_, 0, countStride_);
    SyncFunc<HardEvent::V_S>();
    if (aivId_ < sharedJettyNum_) {
        for (uint32_t start = startTokenId_; start < endTokenId_;) {
            uint32_t count = endTokenId_ - start;
            count = count < batchCapacity_ ? count : batchCapacity_;
            DataCopyExtParams copy{1U, static_cast<uint32_t>(count * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
            SyncFunc<HardEvent::S_MTE2>();
            DataCopyPad(dstRankIdsTensor_, dstRankIdGMTensor_[start], copy, pad);
            SyncFunc<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < count; ++i) {
                int32_t rankId = dstRankIdsTensor_.GetValue(i);
                // Match ordinary URMA: destination IDs outside the group do not contribute a route.
                if (rankId >= 0 && rankId < static_cast<int32_t>(epWorldSize_)) {
                    countsTensor_.SetValue(rankId, countsTensor_.GetValue(rankId) + 1);
                }
            }
            start += count;
        }
        GlobalTensor<uint32_t> counts;
        counts.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(countsGM_) + aivId_ * countStride_);
        counts.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        SyncFunc<HardEvent::S_MTE3>();
        DataCopyPad(counts, countsTensor_,
                    DataCopyExtParams{1U, static_cast<uint32_t>(countStride_ * sizeof(uint32_t)), 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE3_S>();
    }
    SyncAll<true>();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::SendToMoeExpert()
{
    CountTokens();
    if (aivId_ >= sharedJettyNum_) {
        return;
    }
    GM_ADDR stagingGM = windowGM_ - expertPerSizeOnWin_;
    GlobalTensor<XType> dstWinGMTensor;
    for (uint32_t rankId = 0; rankId < epWorldSize_; ++rankId) {
        uint32_t count = countsTensor_.GetValue(rankId);
        if (count == 0) {
            continue;
        }
        uint32_t prefix = 0;
        for (uint32_t core = 0; core < aivId_; ++core) {
            prefix += GetCoreCount(core, rankId);
        }
        bool isRemote = rankId != static_cast<uint32_t>(epRankId_);
        if (isRemote) {
            BeginBatch(rankId);
        }
        uint32_t sent = 0;
        for (uint32_t start = startTokenId_; start < endTokenId_;) {
            uint32_t chunk = endTokenId_ - start;
            chunk = chunk < batchCapacity_ ? chunk : batchCapacity_;
            DataCopyExtParams copy{1U, static_cast<uint32_t>(chunk * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
            SyncFunc<HardEvent::S_MTE2>();
            DataCopyPad(dstRankIdsTensor_, dstRankIdGMTensor_[start], copy, pad);
            SyncFunc<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < chunk; ++i) {
                if (dstRankIdsTensor_.GetValue(i) != static_cast<int32_t>(rankId)) {
                    continue;
                }
                uint32_t token = start + i;
                GM_ADDR remote = GetWindAddrByRankId(rankId) + epRankId_ * expertPerSizeOnWin_ +
                                 static_cast<uint64_t>(prefix + sent) * hAlignWinSize_;
                GM_ADDR local = stagingGM + static_cast<uint64_t>(token) * hAlignWinSize_;
                dstWinGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(isRemote ? local : remote));
                dstWinGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                ProcessToken(dstWinGMTensor, token);
                ++sent;
                if (isRemote) {
                    PrepareWrite(remote, local, hOutSize_, count - sent + 1);
                }
            }
            start += chunk;
        }
    }
    DrainPending();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::SetStatus()
{
    // Every data batch must complete before any core publishes the rank completion flag.
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    SyncAll<true>(); // Wait for all cores to finish counting
    if (startRankId_ >= epWorldSize_) {
        return;
    }

    // Write status into the destination ranks' state areas
    // Write location: destination rank's state area + this rank's offset
    GlobalTensor<int32_t> rankGMTensor;
    for (uint32_t rankId = startRankId_; rankId < endRankId_; ++rankId) {
        uint32_t count = 0;
        for (uint32_t core = 0; core < sharedJettyNum_; ++core) {
            count += GetCoreCount(core, rankId);
        }
        statusTensor_.SetValue((rankId - startRankId_) * 8 + 1, count);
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
            // Rebind the core-owned shared jetty for the status phase.
            BeginBatch(rankId);
            PrepareWrite(remoteAddr + sizeof(int32_t), localAddr + sizeof(int32_t), sizeof(int32_t), 1);
            PrepareWrite(remoteAddr, localAddr, sizeof(int32_t), 1);
        }
    }
    DrainPending();
    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::BufferInit()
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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::WaitDispatch()
{
    // Wait for all ranks to finish sending data.
    // Poll the state area until every rank's status flag becomes 1.0f.

    BufferInit();
    startRankId_ = startStatusIndex_;
    endRankId_ = startRankId_ + recStatusNumPerCore_;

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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::LocalWindowCopy()
{
    // Read received data from the local window and copy it to the output tensor.
    // The output is packed compactly in source-rank order, each segment as long as that source rank's token count.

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

    // Received token counts of all source ranks before this core's first source rank form the output offset.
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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::SendWindowToRank(uint32_t rankId,
                                                                                                     GM_ADDR epochAddr)
{
    BeginBatch(rankId);
    GM_ADDR remoteWin = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[rankId]);
    uint32_t start = 0;
    uint32_t remaining = axisBS_;
    uint64_t sourceBytes = static_cast<uint64_t>(axisBS_) * hOutSize_;
    GM_ADDR src = windowGM_ + STATE_SIZE;
    // All sources and Jettys overwrite one BS receive block, separate from the read-only source.
    GM_ADDR dst = remoteWin + STATE_SIZE + sourceBytes;
    if (mode_ == 2) {
        uint32_t peerTokens = axisBS_ / epWorldSize_;
        uint64_t peerBytes = static_cast<uint64_t>(peerTokens) * hOutSize_;
        uint32_t end = 0;
        SplitToCore(peerTokens, sharedJettyNum_, start, end);
        remaining = end - start;
        uint64_t tokenOffsetBytes =
            static_cast<uint64_t>(rankId) * peerBytes + static_cast<uint64_t>(start) * hOutSize_;
        src += tokenOffsetBytes;
        dst += tokenOffsetBytes;
    }
    uint32_t channelIndex = rankId < static_cast<uint32_t>(epRankId_) ? rankId : rankId - 1;
    while (remaining != 0) {
        uint32_t count = remaining < batchCapacity_ ? remaining : batchCapacity_;
        if (outstandingWrites_ > drainThreshold_ - count) {
            DrainPending();
        }
        // Streaming knows the batch length: keep budget checks and commit bookkeeping outside the token loop.
        for (uint32_t i = 0; i < count; ++i) {
            auto& peerHandle = hcomm_.GetHandleRef(batchHandle_, channelIndex, dst);
            hcomm_.WriteNbi(peerHandle, dst, src, hOutSize_);
            src += hOutSize_;
            dst += hOutSize_;
        }
        hcomm_.BatchCommit(batchHandle_);
        outstandingWrites_ += count;
        remaining -= count;
    }
    // Each (source rank, core) has a separate epoch flag, including cores with an empty BS range.
    GM_ADDR flag =
        remoteWin + STREAM_FLAGS_OFFSET +
        (static_cast<uint64_t>(epRankId_) * BandwidthTestTiling::URMA_MAX_SHARED_JETTYS + aivId_) * sizeof(uint32_t);
    PrepareWrite(flag, epochAddr, sizeof(uint32_t), 1);
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::StreamFromWindow()
{
    if (aivId_ >= sharedJettyNum_) {
        return;
    }
    tpipe_->InitBuffer(batchBuf_, batchBufferBytes_);
    batchTensor_ = batchBuf_.Get<uint8_t>();
    windowGM_ = reinterpret_cast<GM_ADDR>(context_->epHcclBuffer_[epRankId_]);
    auto epochAddr = reinterpret_cast<__gm__ uint32_t*>(windowGM_ + STREAM_EPOCH_OFFSET + aivId_ * STREAM_FLAG_STRIDE);
    uint32_t epoch = ReadGmByPassDCache(epochAddr) + 1U;
    WriteGmByPassDCache(epochAddr, epoch);
    if (mode_ == 4) {
        uint32_t remoteRank = RemoteRankForJetty(aivId_);
        SendWindowToRank(remoteRank, reinterpret_cast<GM_ADDR>(epochAddr));
        DrainPending();
        uint32_t senderJetty = static_cast<uint32_t>(epRankId_) < remoteRank ? static_cast<uint32_t>(epRankId_) :
                                                                               static_cast<uint32_t>(epRankId_ - 1);
        auto flag = reinterpret_cast<__gm__ uint32_t*>(
            windowGM_ + STREAM_FLAGS_OFFSET +
            (static_cast<uint64_t>(remoteRank) * BandwidthTestTiling::URMA_MAX_SHARED_JETTYS + senderJetty) *
                sizeof(uint32_t));
        while (static_cast<int32_t>(ReadGmByPassDCache(flag) - epoch) < 0) {
        }
        return;
    }
    if (mode_ == 3) {
        for (uint32_t k = 0; k < peersPerJetty_; ++k) {
            uint32_t delta = 1 + (aivId_ + k * (epWorldSize_ - 1) / peersPerJetty_) % (epWorldSize_ - 1);
            uint32_t peer = (static_cast<uint32_t>(epRankId_) + delta) % epWorldSize_;
            SendWindowToRank(peer, reinterpret_cast<GM_ADDR>(epochAddr));
        }
        DrainPending();
        // Invert the same cyclic mapping: only these source ranks send to this rank on this Jetty.
        for (uint32_t k = 0; k < peersPerJetty_; ++k) {
            uint32_t delta = 1 + (aivId_ + k * (epWorldSize_ - 1) / peersPerJetty_) % (epWorldSize_ - 1);
            uint32_t source = (static_cast<uint32_t>(epRankId_) + epWorldSize_ - delta) % epWorldSize_;
            auto flag = reinterpret_cast<__gm__ uint32_t*>(
                windowGM_ + STREAM_FLAGS_OFFSET +
                (static_cast<uint64_t>(source) * BandwidthTestTiling::URMA_MAX_SHARED_JETTYS + aivId_) *
                    sizeof(uint32_t));
            while (static_cast<int32_t>(ReadGmByPassDCache(flag) - epoch) < 0) {
            }
        }
        return;
    }
    for (uint32_t rankId = 0; rankId < epWorldSize_; ++rankId) {
        if (rankId != static_cast<uint32_t>(epRankId_)) {
            SendWindowToRank(rankId, reinterpret_cast<GM_ADDR>(epochAddr));
        }
    }
    DrainPending();
    for (uint32_t rankId = 0; rankId < epWorldSize_; ++rankId) {
        if (rankId != static_cast<uint32_t>(epRankId_)) {
            auto flag = reinterpret_cast<__gm__ uint32_t*>(
                windowGM_ + STREAM_FLAGS_OFFSET +
                (static_cast<uint64_t>(rankId) * BandwidthTestTiling::URMA_MAX_SHARED_JETTYS + aivId_) *
                    sizeof(uint32_t));
            while (static_cast<int32_t>(ReadGmByPassDCache(flag) - epoch) < 0) {
            }
        }
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTestUrmaSharedJetty<TemplateBandwidthTestTypeFunc>::Process()
{
    // Main processing function.
    // mode=0: full flow (send + sync + receive)
    // mode=1: business send mode (send + sync, output not collected; for bandwidth tests)
    // mode=2/3/4: send from the Win per each traffic model, wait for completion, no business data moved or checked
    if ASCEND_IS_AIV {
        if (mode_ == 0) {
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
            LocalWindowCopy();
        } else if (mode_ == 1) {
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
        } else if (mode_ >= 2 && mode_ <= 4) {
            StreamFromWindow();
        }
    }
}

} // namespace BandwidthTestImpl
#endif // BANDWIDTH_TEST_URMA_SHARED_JETTY_H
