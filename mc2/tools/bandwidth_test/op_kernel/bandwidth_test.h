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
 * \file bandwidth_test.h
 * \brief
 */

#ifndef BANDWIDTH_TEST_H
#define BANDWIDTH_TEST_H

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "kernel_tiling/kernel_tiling.h"
#include "bandwidth_test_tiling.h"
#include "adv_api/hccl/hccl.h"
#include "../../../common/op_kernel/mc2_distribute_base.h"
#include "../../../common/op_kernel/mc2_kernel_utils.h"
#include "../../../common/op_kernel/mc2_kernel_context.h"

#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_v2_base.h"
#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_v2_constant.h"

namespace BandwidthTestImpl {

using namespace AscendC;
using namespace Mc2Kernel;
using namespace Mc2Aclnn;

#define TemplateBandwidthTestTypeClass typename XType, typename YType
#define TemplateBandwidthTestTypeFunc XType, YType

// Sender-side max tokens per batch (granularity for MTE2 bulk row loads and MTE3 merged copies)
constexpr uint32_t MAX_SEND_BATCH_TOKENS = 32U;

template <TemplateBandwidthTestTypeClass>
class BandwidthTest {
public:
    __aicore__ inline BandwidthTest(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId, GM_ADDR y, GM_ADDR receiveCnt,
                                GM_ADDR workspaceGM, TPipe* pipe, const BandwidthTestTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // O(N) precomputation of per-token window slots: per-core histogram -> workspace count matrix ->
    // cross-core prefix sum; the result is fully equivalent to the original O(N^2) per-token global ordering
    __aicore__ inline void CalSendSlotBase();
    __aicore__ inline void SendToMoeExpert();
    __aicore__ inline void RawWindowWrite();
    __aicore__ inline void RttLatencyTest();
    __aicore__ inline void SetStatus();
    __aicore__ inline void WaitDispatch();
    __aicore__ inline void LocalWindowCopy();
    __aicore__ inline void BufferInit();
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
    GlobalTensor<XType> xGMTensor_;                // Input data x
    GlobalTensor<int32_t> dstRankIdGMTensor_;      // Expert ID (determines the destination rank)
    GlobalTensor<YType> yGMTensor_;                // Output data y
    GlobalTensor<int32_t> receiveCntGMTensor_;     // Received token count
    GlobalTensor<float> windowInStatusFp32Tensor_; // Window state area (used for synchronization)
    LocalTensor<XType> xTmpTensor_;                // UB staging rows for batched pipelined sends
    LocalTensor<int32_t> dstRankIdsTensor_;        // Locally cached dst_rank_id array
    LocalTensor<int32_t> statusTensor_;            // Status data
    LocalTensor<float> statusFp32Tensor_;          // Status data (FP32 view)
    LocalTensor<int32_t> histRowTensor_;   // Per-destination-rank counts within this core's token range (histogram row)
    LocalTensor<int32_t> slotBaseTensor_;  // Per-rank starting slot for this core (O(1) increments while sending)
    LocalTensor<int32_t> rankTotalTensor_; // Per-rank send totals across all cores (consumed by SetStatus)
    LocalTensor<int32_t> matrixReadTensor_; // Chunked read-back buffer for the count matrix
    TBuf<> dstRankIdsBuf_;                  // dst_rank_id buffer
    TBuf<> statusBuf_;                      // Status buffer
    TBuf<> waitStatusBuf_;                  // Wait-status buffer
    TBuf<> gatherMaskOutBuf_;               // Scratch buffer (used in the WaitDispatch stage)
    TBuf<> scalarBuf_;                      // Scalar buffer
    TBuf<> slotCalcBuf_;                    // Slot-calculation buffer [histRow | slotBase | rankTotal]
    TBuf<> matrixReadBuf_;                  // Count-matrix read-back buffer
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> xQueue_; // Batched pipelined send queue

    // Global memory addresses
    GM_ADDR yGM_;                // GM address of output y
    GM_ADDR receiveCntGM_;       // GM address of the receive count
    GM_ADDR statusSpaceGm_;      // GM address of the status space
    GM_ADDR windowGM_;           // GM address of the local window
    GM_ADDR recvCntWorkspaceGM_; // User workspace holding the cross-core count matrix

    // HCCL communication context
    __gm__ Mc2MoeContext* context_{nullptr};

    uint32_t axisBS_{0};                 // Batch size (token count)
    uint32_t axisH_{0};                  // Hidden size (feature dimension)
    uint32_t aivNum_{0};                 // Total AIV core count
    uint32_t epWorldSize_{0};            // Total rank count
    int32_t epRankId_{0};                // Current rank ID
    int32_t mode_{0};                    // Mode: 0 = full flow, 1 = business send (send + notify + wait)
    uint32_t aivId_{0};                  // Current AIV core ID
    uint32_t globalBS_{0};               // Global max batch size
    uint32_t hOutSize_{0};               // Output hidden size in bytes
    uint32_t hAlignWinSize_{0};          // Window-aligned hidden size
    uint32_t hOutAlignUbSize_{0};        // UB-aligned hidden size
    uint32_t hAlignSize_{0};             // UB-aligned hidden size
    uint32_t hAlignUbCnt_{0};            // Elements per token after UB alignment
    uint32_t startRankId_{0};            // First expert ID handled by this core
    uint32_t endRankId_{0};              // Last expert ID handled by this core
    uint32_t sendExpertNum_{0};          // Expert count handled by this core
    uint32_t totalCnt_{0};               // Total tokens processed
    uint32_t dataState_{0};              // Data state (for double buffering)
    uint32_t totalUsedUB_{0};            // UB bytes used so far
    uint64_t winDataSizeOffset_{0};      // Window data-area offset
    uint64_t expertPerSizeOnWin_{0};     // Window space per expert
    uint32_t stateOffset_{0};            // State offset (32 bytes)
    uint32_t recStatusNumPerCore_{0};    // Rank count this core waits on
    uint32_t rscvStatusNum_{0};          // Total rank count to wait on
    uint32_t remainderRankNum_{0};       // Remaining ranks after distribution
    uint32_t startStatusIndex_{0};       // Starting status index
    uint32_t totalUbSize_{0};            // Total UB size
    uint64_t totalWinSizeEp_{0};         // Total window size
    uint32_t wsRowPitchInts_{0};         // Count-matrix row pitch (int32 units)
    uint32_t matrixReadRowsPerChunk_{0}; // Count-matrix rows read back per chunk
    uint32_t sendBatchTokenNum_{1};      // Tokens per batch
    uint32_t sendQueueDepth_{1};         // Send queue buffer count (1 or 2)
    float sumTarget_;                    // Status-sync target value (1.0)
};

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::Init(GM_ADDR context, GM_ADDR x, GM_ADDR dstRankId,
                                                                          GM_ADDR y, GM_ADDR receiveCnt,
                                                                          GM_ADDR workspaceGM, TPipe* pipe,
                                                                          const BandwidthTestTilingData* tilingData)
{
    tpipe_ = pipe;
    aivId_ = GetBlockIdx(); // Get the current core ID

    // HCCL window initialization
    totalWinSizeEp_ = tilingData->totalWinSize;
    context_ = (__gm__ Mc2MoeContext*)context;

    // Read configuration from tiling
    totalUbSize_ = static_cast<uint32_t>(tilingData->totalUbSize);
    axisBS_ = tilingData->maxBs;   // Token count
    axisH_ = tilingData->dataSize; // Hidden size
    epWorldSize_ = tilingData->worldSize;
    globalBS_ = tilingData->maxBs * epWorldSize_;
    aivNum_ = tilingData->aivNum;
    mode_ = tilingData->mode;

    // User workspace: cross-core count matrix
    // Layout matrix[aivId][rankId] with a row pitch of wsRowPitchInts_ int32s; this op owns the workspace
    // exclusively and writes before reading on every call
    recvCntWorkspaceGM_ = AscendC::GetUserWorkspace(workspaceGM);
    wsRowPitchInts_ = Ceil(epWorldSize_, 8U) * 8U;

    // Initialize window state
    TBuf<> dataStateBuf;
    tpipe_->InitBuffer(dataStateBuf, UB_ALIGN);
    uint32_t epRankIdHccl{0};
    uint32_t epWorldSizeHccl{0};
    epRankIdHccl = context_->epRankId;
    statusSpaceGm_ = (GM_ADDR)(context_->epHcclBuffer_[epRankIdHccl]);
    epWorldSizeHccl = epWorldSize_;
    GlobalTensor<uint32_t> selfDataStatusGMTensor;
    epRankId_ = epRankIdHccl;
    selfDataStatusGMTensor.SetGlobalBuffer(
        (__gm__ uint32_t*)(statusSpaceGm_ + DISPATCH_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN));
    dataState_ = MoeDistributeV2Base::InitWinState(selfDataStatusGMTensor, epRankIdHccl, epWorldSizeHccl, epRankId_,
                                                   epWorldSize_, epWorldSize_, globalBS_, dataStateBuf);

    // Set up global tensors
    xGMTensor_.SetGlobalBuffer((__gm__ XType*)x);
    dstRankIdGMTensor_.SetGlobalBuffer((__gm__ int32_t*)dstRankId);
    yGMTensor_.SetGlobalBuffer((__gm__ YType*)y);
    receiveCntGMTensor_.SetGlobalBuffer((__gm__ int32_t*)receiveCnt);

    yGM_ = y;
    receiveCntGM_ = receiveCnt;

    // Compute alignment parameters
    hOutSize_ = axisH_ * sizeof(XType);                                  // Raw hidden size
    hAlignSize_ = Ceil(axisH_ * sizeof(XType), UB_ALIGN) * UB_ALIGN;     // 32-byte UB alignment
    hAlignWinSize_ = Ceil(hAlignSize_, WIN_ADDR_ALIGN) * WIN_ADDR_ALIGN; // 512-byte window alignment
    hOutAlignUbSize_ = hAlignSize_;
    hAlignUbCnt_ = hAlignSize_ / sizeof(XType);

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
    totalUsedUB_ += statusBufSize;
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

    // Routing and slot-calculation buffers are only needed by the routed modes (0/1); mode 2 (raw window
    // write) reuses the slot-calc region as per-remote-rank cursors only, and mode 5 (RTT) uses none of
    // them. Skipping them keeps large-bs streaming configs within the UB budget.
    if (mode_ != 2 && mode_ != 5) {
        // dst_rank_id cache: the int32 view vs the 256B-aligned int16 layout, whichever is larger
        uint32_t dstRankIdsSize = Ceil(axisBS_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
        uint32_t bsAlign256 = Ceil(axisBS_ * sizeof(int16_t), ALIGNED_LEN_256) * ALIGNED_LEN_256;
        uint32_t dstRankIdsBufSize = dstRankIdsSize > bsAlign256 ? dstRankIdsSize : bsAlign256;
        tpipe_->InitBuffer(dstRankIdsBuf_, dstRankIdsBufSize);
        totalUsedUB_ += dstRankIdsBufSize;
        dstRankIdsTensor_ = dstRankIdsBuf_.Get<int32_t>();

        // Slot-calculation buffer: [core histogram | core slot bases | all-core rank totals]
        uint32_t slotCalcSize = Ceil(3 * wsRowPitchInts_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
        tpipe_->InitBuffer(slotCalcBuf_, slotCalcSize);
        totalUsedUB_ += slotCalcSize;
        histRowTensor_ = slotCalcBuf_.GetWithOffset<int32_t>(epWorldSize_, 0);
        slotBaseTensor_ = slotCalcBuf_.GetWithOffset<int32_t>(epWorldSize_, wsRowPitchInts_ * sizeof(int32_t));
        rankTotalTensor_ = slotCalcBuf_.GetWithOffset<int32_t>(epWorldSize_, 2 * wsRowPitchInts_ * sizeof(int32_t));

        // Chunked read-back buffer for the count matrix
        uint32_t matrixRowBytes = wsRowPitchInts_ * sizeof(int32_t);
        uint32_t matrixReadBufSize = matrixRowBytes > 4096 ? matrixRowBytes : 4096;
        tpipe_->InitBuffer(matrixReadBuf_, matrixReadBufSize);
        totalUsedUB_ += matrixReadBufSize;
        matrixReadTensor_ = matrixReadBuf_.Get<int32_t>();
        matrixReadRowsPerChunk_ = matrixReadBufSize / matrixRowBytes;
    } else if (mode_ == 2) {
        // Raw window write reuses the slot-calc region as per-remote-rank cursors (first remoteRankNum entries)
        uint32_t cursorBufSize = Ceil(epWorldSize_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
        tpipe_->InitBuffer(slotCalcBuf_, cursorBufSize);
        totalUsedUB_ += cursorBufSize;
        slotBaseTensor_ = slotCalcBuf_.Get<int32_t>();
    }

    // Initialize the batched pipelined send queue
    // Double buffering: while MTE3 writes one batch to the window, MTE2 prefetches the next batch into the
    // other UB block, keeping the copy engines continuously busy
    uint64_t ubBudget = (totalUbSize_ < MAX_UB_SIZE) ? totalUbSize_ : MAX_UB_SIZE;
    uint64_t leftUb = (ubBudget > totalUsedUB_) ? (ubBudget - totalUsedUB_) : 0;
    uint32_t maxAffordableTokens = static_cast<uint32_t>(leftUb / hAlignSize_);
    if (maxAffordableTokens == 0) {
        maxAffordableTokens = 1;
    }
    sendQueueDepth_ = (maxAffordableTokens >= 2) ? BUFFER_NUM : BUFFER_SINGLE;
    sendBatchTokenNum_ = maxAffordableTokens / sendQueueDepth_;
    if (sendBatchTokenNum_ == 0) {
        sendBatchTokenNum_ = 1;
    }
    if (sendBatchTokenNum_ > MAX_SEND_BATCH_TOKENS) {
        sendBatchTokenNum_ = MAX_SEND_BATCH_TOKENS;
    }
    tpipe_->InitBuffer(xQueue_, sendQueueDepth_, sendBatchTokenNum_ * hAlignSize_);
    totalUsedUB_ += sendQueueDepth_ * sendBatchTokenNum_ * hAlignSize_;
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::SplitToCore(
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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::CalSendSlotBase()
{
    // Precompute each token's window slot in one pass via the workspace count matrix, replacing the original
    // per-token O(N) vector counting (O(N^2) overall). Slot equivalence: contiguous per-core token segments
    // plus matrix-row prefix sums equal the original global token-order counting, keeping the receive-side
    // window layout unchanged
    uint32_t startTokenId = 0;
    uint32_t endTokenId = 0;
    uint32_t sendTokenNum = 0;
    SplitToCore(axisBS_, aivNum_, startTokenId, endTokenId, sendTokenNum);

    // Count this core's token range per destination rank (histogram, one scan)
    Duplicate<int32_t>(histRowTensor_, 0, epWorldSize_);
    Duplicate<int32_t>(slotBaseTensor_, 0, epWorldSize_);
    Duplicate<int32_t>(rankTotalTensor_, 0, epWorldSize_);
    SyncFunc<AscendC::HardEvent::V_S>();
    for (uint32_t tokenIndex = startTokenId; tokenIndex < endTokenId; ++tokenIndex) {
        uint32_t toDstRankId = static_cast<uint32_t>(dstRankIdsTensor_(tokenIndex));
        histRowTensor_(toDstRankId) = histRowTensor_(toDstRankId) + 1;
    }

    // Write this core's histogram row into the workspace matrix, visible after the all-core barrier
    SyncFunc<AscendC::HardEvent::S_MTE3>();
    GlobalTensor<int32_t> wsMatrixGT;
    wsMatrixGT.SetGlobalBuffer(
        (__gm__ int32_t*)(recvCntWorkspaceGM_ + (uint64_t)aivId_ * wsRowPitchInts_ * sizeof(int32_t)));
    DataCopyExtParams rowCopyParams{1U, static_cast<uint32_t>(epWorldSize_ * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPad(wsMatrixGT, histRowTensor_, rowCopyParams);
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    SyncAll<true>();

    // Read back the full matrix in chunks and accumulate: row sums give per-rank totals, a snapshot before row aivId_
    // gives the slot bases Element-wise scalar accumulation needs aivNum*worldSize scalar UB accesses and dominates the
    // fixed overhead for small configs; use one Add per row instead
    Duplicate<int32_t>(histRowTensor_, 0,
                       wsRowPitchInts_); // Reuse the histogram row as the accumulator (its matrix row write is done)
    DataCopyPadExtParams<int32_t> rowReadPadParams{false, 0U, 0U, 0U};
    for (uint32_t rowStart = 0; rowStart < aivNum_; rowStart += matrixReadRowsPerChunk_) {
        uint32_t rowCnt = aivNum_ - rowStart;
        if (rowCnt > matrixReadRowsPerChunk_) {
            rowCnt = matrixReadRowsPerChunk_;
        }
        GlobalTensor<int32_t> wsChunkGT;
        wsChunkGT.SetGlobalBuffer(
            (__gm__ int32_t*)(recvCntWorkspaceGM_ + (uint64_t)rowStart * wsRowPitchInts_ * sizeof(int32_t)));
        DataCopyExtParams chunkCopyParams{1U, static_cast<uint32_t>(rowCnt * wsRowPitchInts_ * sizeof(int32_t)), 0U, 0U,
                                          0U};
        DataCopyPad(matrixReadTensor_, wsChunkGT, chunkCopyParams, rowReadPadParams);
        SyncFunc<AscendC::HardEvent::MTE2_V>();
        for (uint32_t row = 0; row < rowCnt; ++row) {
            if (rowStart + row == aivId_) {
                DataCopy(slotBaseTensor_, histRowTensor_, wsRowPitchInts_); // Slot base = sum of rows before aivId_
            }
            Add(histRowTensor_, histRowTensor_, matrixReadTensor_[row * wsRowPitchInts_], wsRowPitchInts_);
        }
        SyncFunc<AscendC::HardEvent::V_MTE2>(); // The next chunk's MTE2 must not overwrite the read-back buffer before
                                                // this chunk's V accumulation finishes
    }
    DataCopy(rankTotalTensor_, histRowTensor_, wsRowPitchInts_); // Per-rank send totals = sum of all rows
    SyncFunc<AscendC::HardEvent::V_S>();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::SendToMoeExpert()
{
    // Send tokens to the destination ranks' windows with batched pipelining:
    // 1. MTE2 loads a batch of GM tokens into UB (one instruction, each row auto-padded to hAlignSize_)
    // 2. MTE3 writes tokens to the destination window; adjacent tokens with the same destination rank
    //    merge into one multi-block DataCopy
    // 3. Queue double buffering: while MTE3 writes one batch, MTE2 prefetches the next, so no SyncFunc
    //    blocks the pipeline
    // Slots come from slotBaseTensor_ precomputed by CalSendSlotBase and increment in O(1) while sending

    // Compute this core's token range
    uint32_t startTokenId = 0;
    uint32_t endTokenId = 0;
    uint32_t sendTokenNum = 0;
    SplitToCore(axisBS_, aivNum_, startTokenId, endTokenId, sendTokenNum);

    if (startTokenId >= axisBS_) {
        return;
    }
    uint32_t tokenNum = endTokenId - startTokenId;

    GlobalTensor<XType> dstWinGMTensor;
    DataCopyExtParams inBatchParams{1U, hOutSize_, 0U, 0U, 0U};
    DataCopyPadExtParams<XType> inPadParams{true, 0U, 0U, static_cast<XType>(0)};
    // Merged MTE3 copy params: hAlignSize_ bytes per block, adjacent UB rows (srcStride=0), window row pitch as
    // dstStride
    DataCopyExtParams outRunParams{1U, hAlignSize_, 0U, hAlignWinSize_ - hAlignSize_, 0U};

    // Batched pipelined send
    for (uint32_t batchStart = 0; batchStart < tokenNum; batchStart += sendBatchTokenNum_) {
        uint32_t batchTokenNum = tokenNum - batchStart;
        if (batchTokenNum > sendBatchTokenNum_) {
            batchTokenNum = sendBatchTokenNum_;
        }

        // MTE2: load one batch of tokens into UB, adjacent rows automatically spaced by hAlignSize_
        xTmpTensor_ = xQueue_.AllocTensor<XType>();
        inBatchParams.blockCount = batchTokenNum;
        DataCopyPad(xTmpTensor_, xGMTensor_[static_cast<uint64_t>(startTokenId + batchStart) * axisH_], inBatchParams,
                    inPadParams);
        xQueue_.EnQue(xTmpTensor_);
        xTmpTensor_ = xQueue_.DeQue<XType>();

        // MTE3: write tokens to the destination window; adjacent same-rank tokens merge into one multi-block copy
        uint32_t j = 0;
        while (j < batchTokenNum) {
            uint32_t toDstRankId = static_cast<uint32_t>(dstRankIdsTensor_(startTokenId + batchStart + j));
            uint32_t slotStart = static_cast<uint32_t>(slotBaseTensor_(toDstRankId));
            uint32_t runLen = 1;
            while ((j + runLen < batchTokenNum) &&
                   static_cast<uint32_t>(dstRankIdsTensor_(startTokenId + batchStart + j + runLen)) == toDstRankId) {
                ++runLen;
            }
            slotBaseTensor_(toDstRankId) = static_cast<int32_t>(slotStart + runLen);

            // Destination window address: destination rank window + this rank's partition + consecutive slots
            GM_ADDR rankGM = (__gm__ uint8_t*)(GetWindAddrByRankId(toDstRankId) + epRankId_ * expertPerSizeOnWin_ +
                                               (uint64_t)slotStart * hAlignWinSize_);
            dstWinGMTensor.SetGlobalBuffer((__gm__ XType*)rankGM);
            outRunParams.blockCount = runLen;
            DataCopyPad(dstWinGMTensor, xTmpTensor_[j * hAlignUbCnt_], outRunParams);
            j += runLen;
        }
        xQueue_.FreeTensor<XType>(xTmpTensor_);
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::RawWindowWrite()
{
    // Raw window-write streaming (diagnostic): drops routing/slot calculation/cross-core barriers and
    // measures the real throughput ceiling of the MTE3 remote window-write path. One MTE2 per batch (loading
    // real tokens) plus one 16KB MTE3 per token; the write shape matches the mode=1 send stage. Comparing
    // with mode=1 separates "protocol/logic overhead" from "link/engine ceiling"; mode=2 link bytes = all
    // tokens (including the part that would stay local in mode=1), so link bandwidth = bs*bytes/duration and
    // the script's *(ws-1)/ws reduction does not apply
    uint32_t startTokenId = 0;
    uint32_t endTokenId = 0;
    uint32_t sendTokenNum = 0;
    SplitToCore(axisBS_, aivNum_, startTokenId, endTokenId, sendTokenNum);
    if (sendTokenNum == 0) {
        return;
    }
    uint32_t remoteRankNum = epWorldSize_ - 1U;
    if (remoteRankNum == 0) {
        return; // No cross-card link to measure with a single rank
    }
    uint32_t tokenNum = endTokenId - startTokenId;

    // Rotate over remote ranks (skipping this rank); each remote rank gets an independent cursor (reusing
    // the first remoteRankNum entries of slotBaseTensor_). Cursors start staggered per core: if all cores
    // advanced from 0 in lockstep, the write streams would keep hitting the same remote address range,
    // triggering link/peer write-address hotspots, and effective throughput would fall below disjoint
    // writes; staggered starts keep each core's write range disjoint
    uint32_t slotSpan = globalBS_ / epWorldSize_; // Slot capacity within a destination rank's partition (token count)
    if (slotSpan == 0) {
        slotSpan = 1;
    }
    for (uint32_t r = 0; r < remoteRankNum; ++r) {
        slotBaseTensor_(r) = static_cast<int32_t>((aivId_ * sendBatchTokenNum_) % slotSpan);
    }

    GlobalTensor<XType> dstWinGMTensor;
    DataCopyExtParams inBatchParams{1U, hOutSize_, 0U, 0U, 0U};
    DataCopyPadExtParams<XType> inPadParams{true, 0U, 0U, static_cast<XType>(0)};
    // Per-token writes (one 16KB token per MTE3): 8-card measurements show "all cores x multiple links x
    // many small in-flight writes" clearly outperforms "few cores per link x one large contiguous write", so
    // the streaming shape matches mode=1's send shape
    DataCopyExtParams outTokenParams{1U, hAlignSize_, 0U, hAlignWinSize_ - hAlignSize_, 0U};

    uint32_t remoteIdx = 0;
    for (uint32_t batchStart = 0; batchStart < tokenNum; batchStart += sendBatchTokenNum_) {
        uint32_t batchTokenNum = tokenNum - batchStart;
        if (batchTokenNum > sendBatchTokenNum_) {
            batchTokenNum = sendBatchTokenNum_;
        }

        xTmpTensor_ = xQueue_.AllocTensor<XType>();
        inBatchParams.blockCount = batchTokenNum;
        DataCopyPad(xTmpTensor_, xGMTensor_[static_cast<uint64_t>(startTokenId + batchStart) * axisH_], inBatchParams,
                    inPadParams);
        xQueue_.EnQue(xTmpTensor_);
        xTmpTensor_ = xQueue_.DeQue<XType>();

        for (uint32_t j = 0; j < batchTokenNum; ++j) {
            // Destination-rank rotation phase is staggered per core: every link is fed by all cores at once,
            // aggregating to about (ws-1) x single-link outbound
            uint32_t remoteSlotIdx = (aivId_ + remoteIdx) % remoteRankNum;
            uint32_t toDstRankId =
                (remoteSlotIdx < static_cast<uint32_t>(epRankId_)) ? remoteSlotIdx : remoteSlotIdx + 1U;
            ++remoteIdx;
            uint32_t cursor = static_cast<uint32_t>(slotBaseTensor_(remoteSlotIdx));
            if (cursor + 1U > slotSpan) {
                cursor = 0; // Wrap within the partition: mode=2 has no reader, so address reuse only changes layout,
                            // not correctness
            }
            slotBaseTensor_(remoteSlotIdx) = static_cast<int32_t>(cursor + 1U);

            GM_ADDR rankGM = (__gm__ uint8_t*)(GetWindAddrByRankId(static_cast<int32_t>(toDstRankId)) +
                                               epRankId_ * expertPerSizeOnWin_ + (uint64_t)cursor * hAlignWinSize_);
            dstWinGMTensor.SetGlobalBuffer((__gm__ XType*)rankGM);
            DataCopyPad(dstWinGMTensor, xTmpTensor_[j * hAlignUbCnt_], outTokenParams);
        }
        xQueue_.FreeTensor<XType>(xTmpTensor_);
    }
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::RttLatencyTest()
{
    // RTT latency measurement (diagnostic, mode=5): a single MTE3 remote window write; the timed interval
    // runs from DataCopy issue until MTE3 drains (SyncFunc MTE3_S returns), excluding MTE2 source
    // preparation. Only AIV 0 executes; other cores idle. Results go into the first 12 bytes of y:
    // [0..1] = raw cycles (uint64), [2] = bytes per transfer (hOutSize_)
    if (aivId_ != 0) {
        return;
    }

    // Use the next rank in the ring as the peer; with ws=1 write to this rank's own window
    // (still measures the local MTE3 write latency)
    int32_t dstRankId = static_cast<int32_t>((static_cast<uint32_t>(epRankId_) + 1U) % epWorldSize_);

    DataCopyExtParams inParams{1U, hOutSize_, 0U, 0U, 0U};
    DataCopyPadExtParams<XType> inPadParams{true, 0U, 0U, static_cast<XType>(0)};
    xTmpTensor_ = xQueue_.AllocTensor<XType>();
    DataCopyPad(xTmpTensor_, xGMTensor_[0], inParams, inPadParams);
    xQueue_.EnQue(xTmpTensor_);
    xTmpTensor_ = xQueue_.DeQue<XType>();
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    // Destination: slot 0 of this rank's partition in the peer rank's window
    GM_ADDR dstAddr = GetWindAddrByRankId(dstRankId) + epRankId_ * expertPerSizeOnWin_;
    GlobalTensor<XType> dstWinGMTensor;
    dstWinGMTensor.SetGlobalBuffer((__gm__ XType*)dstAddr);
    dstWinGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams outParams{1U, hOutSize_, 0U, 0U, 0U};

    // Timed region: DataCopy issue -> MTE3 completion
    uint64_t startCycle = static_cast<uint64_t>(GetSystemCycle());
    DataCopyPad(dstWinGMTensor, xTmpTensor_[0], outParams);
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    uint64_t endCycle = static_cast<uint64_t>(GetSystemCycle());
    uint64_t rttCycles = endCycle - startCycle;

    xQueue_.FreeTensor<XType>(xTmpTensor_);

    // Write results to y
    __gm__ uint32_t* resultPtr = reinterpret_cast<__gm__ uint32_t*>(yGM_);
    WriteGmByPassDCache(resultPtr, static_cast<uint32_t>(rttCycles & 0xFFFFFFFFUL));
    WriteGmByPassDCache(resultPtr + 1, static_cast<uint32_t>(rttCycles >> 32U));
    WriteGmByPassDCache(resultPtr + 2, hOutSize_);
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::SetStatus()
{
    // Set the status: per-rank send counts were already computed in CalSendSlotBase (rankTotalTensor_); write
    // them into the state area to notify peers
    // State-area layout: [flag(1.0f), count, rank_id, world_size, ...]
    // Compute this core's rank range
    SplitToCore(epWorldSize_, aivNum_, startRankId_, endRankId_, sendExpertNum_);

    // Fill in each rank's token count
    for (uint32_t curRankId = startRankId_; curRankId < endRankId_; ++curRankId) {
        int32_t cntPosIndex = static_cast<int32_t>((curRankId - startRankId_) * 8 + 1);
        statusTensor_(cntPosIndex) = rankTotalTensor_(curRankId);
    }

    // Drain this core's send pipeline before the all-core barrier: when any core publishes its flag, all
    // cores' tokens must already be in their windows
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    SyncAll<true>();
    if (startRankId_ >= epWorldSize_) {
        return;
    }

    // Write status into the destination ranks' state areas
    // Write location: destination rank's state area + this rank's offset
    GlobalTensor<int32_t> rankGMTensor;
    // The scalar-written statusTensor_ counts must become visible to MTE3 first (previously implicit via
    // PIPE_ALL, explicit after the narrowing)
    SyncFunc<AscendC::HardEvent::S_MTE3>();
    for (uint32_t rankIndex = startRankId_; rankIndex < endRankId_; ++rankIndex) {
        uint32_t toDstRankId = rankIndex;
        uint32_t offset = stateOffset_ * epRankId_; // This rank's offset inside the destination state area
        GM_ADDR rankGM = (__gm__ uint8_t*)(GetWindStateAddrByRankId(toDstRankId) + offset);
        rankGMTensor.SetGlobalBuffer((__gm__ int32_t*)rankGM);
        DataCopy<int32_t>(rankGMTensor, statusTensor_[(rankIndex - startRankId_) * 8], 8UL);
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::BufferInit()
{
    // Re-initialize buffers for the WaitDispatch stage
    tpipe_->Reset();
    totalUsedUB_ = 0U;
    uint32_t waitStatusBufSize = (((recStatusNumPerCore_ * UB_ALIGN) > 256) ? (recStatusNumPerCore_ * UB_ALIGN) : 256);
    tpipe_->InitBuffer(waitStatusBuf_, waitStatusBufSize);
    totalUsedUB_ += waitStatusBufSize;
    uint64_t recvWinBlockNumSpace = epWorldSize_ * sizeof(float);
    uint64_t recStatusNumPerCoreSpace = Ceil(recStatusNumPerCore_ * sizeof(float), UB_ALIGN) * UB_ALIGN;
    uint64_t gatherMaskOutSize =
        (recStatusNumPerCoreSpace > recvWinBlockNumSpace) ? recStatusNumPerCoreSpace : recvWinBlockNumSpace;
    tpipe_->InitBuffer(gatherMaskOutBuf_, gatherMaskOutSize);
    totalUsedUB_ += gatherMaskOutSize;

    tpipe_->InitBuffer(scalarBuf_, UB_ALIGN * 2);
    totalUsedUB_ += UB_ALIGN * 2;
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::WaitDispatch()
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

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::LocalWindowCopy()
{
    // Read received data from the local window and copy it to the output tensor.
    if (startRankId_ >= rscvStatusNum_) {
        return;
    }

    // Read status data
    TBuf<> localStatusBuf;
    // The state area holds world_size status blocks of 8 int32 (32B) each
    const uint32_t statusCopySize = Ceil(epWorldSize_ * 8 * sizeof(int32_t), UB_ALIGN);
    tpipe_->InitBuffer(localStatusBuf, statusCopySize);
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

    for (uint32_t idx = 0; idx < epWorldSize_; idx++) {
        // Take only the token count (index 1)
        uint32_t receiveCount = localStatusTensor(idx * 8 + 1);
        receiveCntGMTensor_.SetValue(idx, receiveCount);
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();

    uint32_t hOutElemCount = hOutSize_ / sizeof(XType);
    DataCopyPadParams padParams = {false, 0U, 0U, 0U};
    DataCopyExtParams dataCopyOutParams{1U, static_cast<uint32_t>(sendExpertNum_ * sizeof(int32_t)), 0U, 0U, 0U};

    // Initialize the data-copy queue
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> tripleQueue;
    uint32_t leftUBSize = ((totalUbSize_ - totalUsedUB_) / UB_ALIGN) * UB_ALIGN;
    uint32_t dataSize = leftUBSize / BUFFER_NUM;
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
    totalCnt_ = beginIdx;
}

template <TemplateBandwidthTestTypeClass>
__aicore__ inline void BandwidthTest<TemplateBandwidthTestTypeFunc>::Process()
{
    // Main processing function.
    // mode=0: full flow (send + sync + receive)
    // mode=1: business send mode (send + sync, output not collected; for bandwidth tests)
    // mode=2: raw window-write streaming (diagnostic; measures the MTE3 remote-write ceiling)
    // mode=5: RTT latency measurement (single MTE3 remote write, DataCopy issue to MTE3 drain)
    if ASCEND_IS_AIV {
        if (mode_ == 5) {
            RttLatencyTest();
            return;
        }
        if (mode_ != 2) {
            // All cores load dstRankIds uniformly; the later slot calculation and SetStatus use it directly
            DataCopyExtParams dstRankIdsParams = {1U, static_cast<uint32_t>(axisBS_ * sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> dstRankIdsCopyPadParams{false, 0U, 0U, 0U};
            DataCopyPad(dstRankIdsTensor_, dstRankIdGMTensor_, dstRankIdsParams, dstRankIdsCopyPadParams);
            SyncFunc<AscendC::HardEvent::MTE2_S>();

            // O(N) histogram + cross-core prefix sums precompute each token's window slot
            CalSendSlotBase();
        }

        if (mode_ == 0) {
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
            LocalWindowCopy();
        } else if (mode_ == 1) {
            // Business send mode: send + notify + wait (same semantics as the URMA path's mode=1), output
            // not collected. Stop-watch semantics: data has landed in remote windows and this rank has
            // observed all ranks finish sending (collective time, including protocol overhead); compared
            // with mode=2 this separates "protocol/logic overhead" from "link/engine ceiling". WaitDispatch
            // clears the state area
            SendToMoeExpert();
            SetStatus();
            WaitDispatch();
        } else if (mode_ == 2) {
            // Raw-write streaming mode: no routing/slots/cross-core barriers; all tokens are batch-written
            // to remote windows to measure the link ceiling
            RawWindowWrite();
        }
    }
}

} // namespace BandwidthTestImpl
#endif // BANDWIDTH_TEST_H
