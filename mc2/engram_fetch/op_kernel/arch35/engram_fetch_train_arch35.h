/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_FETCH_TRAIN_ARCH35_H
#define ENGRAM_FETCH_TRAIN_ARCH35_H
// 注：核内多流水同步暂保留 SetFlag/WaitFlag（950 代际存量口径），后续迭代迁移 AscendC::Mutex。

#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define ENABLE_ENGRAM_FETCH_KERNEL
#endif

#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "kernel_tiling/kernel_tiling.h"
#include "../../../common/moe/op_kernel/engram_window.h"
#include "../engram_fetch_tiling_data.h"
#include "../engram_fetch_utils.h"
#include "adv_api/hccl/hccl.h"
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif

#include "../../../engram_fetch_grad/op_kernel/arch35/sort/sort_lib.h"

#if defined(ENABLE_ENGRAM_FETCH_KERNEL)
#include "../../../common/moe/op_kernel/moe_engram_train_shared_jetty.h"
#endif

namespace Mc2Kernel {

#if defined(ENABLE_ENGRAM_FETCH_KERNEL)

using namespace AscendC;

template <AscendC::HardEvent event>
__aicore__ inline void EngramFetchTrainSyncFunc()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

constexpr uint32_t ENGRAM_TIMEOUT_US = 60U * 1000U * 1000U;
constexpr uint32_t ENGRAM_CYCLES_PER_US = 1000U;
constexpr uint32_t ENGRAM_LOCAL_PIPE_DEPTH = 16U;
constexpr int STATUS_FLAGS_TIME_CHECK = 1;
constexpr int SEND_INDICES_REMOTE_TIME_CHECK = 2;
constexpr int RECV_INDICES_FROM_PEER_TIME_CHECK = 3;
constexpr int RECV_TOKEN_CHUNK_TIME_CHECK = 4;
constexpr int WAIT_INDICES_READY_FLAG_TIME_CHECK = 5;
constexpr int LOCAL_READ_TABLE_SEND_REMOTE_TIME_CHECK = 6;
constexpr int RETIRE_CREDIT_COUNTER_TIME_CHECK = 7;
constexpr AscendC::UrmaWqeEntry URMA_NO_CQE_FENCE_CFG = {
    .odr = ENGRAM_TRAIN_URMA_ODR,
    .fence = 1,
    .se = 0,
    .cqe = 0,
    .inlineEn = 0,
};

constexpr int32_t CREDIT_READ_SENTINEL = -1;

class EngramFetchTrainArch35 {
public:
    __aicore__ inline EngramFetchTrainArch35() = default;

    template <bool HasSf>
    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched, GM_ADDR fetchedSf,
                                GM_ADDR permOut, GM_ADDR sendCountsOut, GM_ADDR recvCountsOut,
                                GM_ADDR recvLocalEntryOut, GM_ADDR numRecvOut, GM_ADDR workspaceGM,
                                GM_ADDR localStorageAddr, GM_ADDR sfTableAddr, TPipe* pipe,
                                const EngramFetchTilingData* tilingData);

    template <bool HasSf>
    __aicore__ inline void Process();

private:
    __aicore__ inline void TimeoutCheck(uint64_t startTime, int tag);
    template <bool HasSf>
    __aicore__ inline void InitMembers(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched, GM_ADDR fetchedSf,
                                       GM_ADDR permOut, GM_ADDR sendCountsOut, GM_ADDR recvCountsOut,
                                       GM_ADDR recvLocalEntryOut, GM_ADDR numRecvOut, GM_ADDR workspaceGM,
                                       GM_ADDR localStorageAddr, GM_ADDR sfTableAddr, TPipe* pipe,
                                       const EngramFetchTilingData* tilingData);
    __aicore__ inline void InitCommContext(GM_ADDR commContext, uint32_t expectedRanks);
    __aicore__ inline void InitTilingScalars(const EngramFetchTilingData* tilingData);
    template <bool HasSf>
    __aicore__ inline void InitSfMembers(GM_ADDR sfTableAddr, const EngramFetchTilingData* tilingData);
    __aicore__ inline void DeriveSendCoreLayout();
    __aicore__ inline void InitWinLayout();
    __aicore__ inline void InitCoreRoles();
    __aicore__ inline void InitHcommAndPipe();
    __aicore__ inline void InitWorkspaceLayout(const EngramFetchTilingData* tilingData);
    __aicore__ inline void InitUbBuffers();
    __aicore__ inline void InitFlagsAndCounters();

    __aicore__ inline void CountAndSortPhase();
    __aicore__ inline void SortInputIndices();
    __aicore__ inline void RequestDedupCount();
    __aicore__ inline void RequestDedupAggregateAndEmit();
    __aicore__ inline uint32_t LowerBound(LocalTensor<int32_t> values, uint32_t lo, uint32_t hi, int64_t target);
    __aicore__ inline uint32_t SourceAt(uint32_t pos);
    __aicore__ inline void CountRequestTile(uint32_t pos, uint32_t n, uint32_t used);
    __aicore__ inline void CountReceivedTile(uint32_t pos, uint32_t n, uint32_t used);
    template <bool Requester>
    __aicore__ inline uint32_t CompactTile(uint32_t pos, uint32_t n);
    template <bool Requester, bool Emit>
    __aicore__ inline void ScanTiles(uint32_t lo, uint32_t hi, uint32_t base);
    __aicore__ inline void OwnerDedupCount();
    __aicore__ inline void OwnerDedupAggregateAndEmit();
    __aicore__ inline uint32_t SelectRepeatedRuns(uint32_t n);
    __aicore__ inline void ExpandRequests();
    __aicore__ inline void ExpandSlice(uint32_t first, uint32_t last, uint32_t representative, GM_ADDR output,
                                       uint64_t stride, uint32_t bytes);
    __aicore__ inline void ExpandRun(uint32_t first, uint32_t last, uint32_t representative);
    static constexpr uint32_t INDEX_LANES = ALIGNED_LEN_256 / sizeof(int32_t);
    static constexpr uint32_t EXPAND_MIN_ROWS = 8U;
    static constexpr uint32_t EXPAND_BATCH_ROWS = 32U;
    __aicore__ inline uint32_t ExpansionBatch(LocalTensor<int32_t> positions, uint32_t limit, uint32_t dst,
                                              uint32_t bytes, uint32_t& gap);
    __aicore__ inline void ReplicateRow(LocalTensor<uint8_t> row, uint32_t paddedBytes, uint32_t rows);
    __aicore__ inline void WritePartialCounts(LocalTensor<int32_t> cntUb);
    __aicore__ inline void WriteSendCountSlots(GM_ADDR dst, LocalTensor<int32_t> slots);
    __aicore__ inline void ComputeSdisplsLocal();

    __aicore__ inline void LocalCopySlice(GM_ADDR dst, GM_ADDR src, uint64_t len);
    template <bool HasSf>
    __aicore__ inline void LocalReadTablePerToken(int64_t batchLen);
    template <bool HasSf>
    __aicore__ inline void LocalReadTablePerTokenSlow(int64_t batchLen);
    template <bool HasSf>
    __aicore__ inline void LocalReadTablePerTokenPipe(int64_t batchLen, uint32_t hiddenBytesU32);
    template <bool HasSf>
    __aicore__ inline uint32_t LoadTokenPipeSlot(LocalTensor<uint8_t> slotBase, const LocalTensor<int32_t>& indicesUb,
                                                 const LocalTensor<uint32_t>& tokenIdxUb,
                                                 LocalTensor<uint64_t> dstAddrUb, int64_t& jj, int64_t batchLen,
                                                 uint32_t depth, uint32_t dataTileStride, uint32_t sfUbStride,
                                                 uint32_t sfBytesU32, uint32_t hiddenBytesU32);
    template <bool HasSf>
    __aicore__ inline void StoreTokenPipeSlot(LocalTensor<uint8_t> slotBase, LocalTensor<uint64_t> dstAddrUb,
                                              uint32_t n, uint32_t depth, uint32_t dataTileStride, uint32_t sfUbStride,
                                              uint32_t sfBytesU32, uint32_t hiddenBytesU32);
    template <bool HasSf>
    __aicore__ inline bool GetLocalRowAddr(const LocalTensor<int32_t>& indicesUb,
                                           const LocalTensor<uint32_t>& tokenIdxUb, int64_t j, GM_ADDR& src,
                                           GM_ADDR& dst, GM_ADDR& sfSrc, GM_ADDR& sfDst);
    __aicore__ inline void SendCountPhase();
    __aicore__ inline void SendCountToPeers();
    __aicore__ inline void GatherRecvCounts();
    __aicore__ inline void ExchangeIndices();
    __aicore__ inline void SendIndicesToPeers();
    __aicore__ inline void SendIndicesLocal(int32_t sendCount, int64_t sdispl, GM_ADDR localWinBase);
    __aicore__ inline void SendIndicesRemote(uint32_t dstRank, int32_t sendCount, int64_t sdispl, GM_ADDR localWinBase);
    __aicore__ inline void RecvIndicesFromPeers();
    __aicore__ inline void RecvIndicesFromPeer(GM_ADDR localWinBase, uint32_t srcRank, int32_t recvCount,
                                               int64_t rdispl);
    template <bool HasSf>
    __aicore__ inline void LocalReadTableAndSend();
    template <bool HasSf>
    __aicore__ inline void LocalReadTableAndSendLocal(uint32_t subIdx, int32_t sendCount, uint32_t indicesBufCap,
                                                      int64_t srcDispl, int64_t dstDispl);
    template <bool HasSf>
    __aicore__ inline void IssueLocalReadChunk(uint32_t chunkLen, int64_t curIdx, int64_t curDst,
                                               LocalTensor<int32_t> indicesUb, LocalTensor<uint32_t> tokenIdxUb,
                                               GlobalTensor<int32_t> indicesGM, GlobalTensor<uint32_t> tokenIdxBatchGM);
    template <bool HasSf>
    __aicore__ inline void LocalReadTableAndSendRemote(uint32_t subIdx, uint32_t dstRank, int32_t sendCount,
                                                       int64_t rdispl, uint32_t indicesBufCap, uint32_t dstIdx);
    __aicore__ inline void WaitRemoteCreditSlot(uint32_t dstRank, uint32_t subIdx, uint32_t totalSent,
                                                uint32_t indicesBufCap, int32_t& remoteReadCnt);
    template <bool HasSf>
    __aicore__ inline void SendRemoteChunk(uint64_t handle, GM_ADDR remoteCounterAddr, GM_ADDR remoteSubIdxBase,
                                           uint32_t dstRank, uint32_t totalSent, uint32_t chunkLen, int64_t cur,
                                           LocalTensor<int32_t> indicesUb, GlobalTensor<int32_t> recvGM,
                                           uint32_t slotIdx, bool isLast);
    __aicore__ inline GM_ADDR GetTableRowSrc(int32_t globalIdx, uint32_t numEntriesU32);
    __aicore__ inline GM_ADDR GetSfRowSrc(int32_t globalIdx, uint32_t numEntriesU32);
    template <bool HasSf>
    __aicore__ inline void GatherRowsToStaging(const LocalTensor<int32_t>& indicesUb, uint32_t chunkLen,
                                               uint32_t slotIdx);
    template <bool HasSf>
    __aicore__ inline void GatherSlowRows(const LocalTensor<int32_t>& indicesUb, GM_ADDR stagingBase, uint32_t chunkLen,
                                          uint32_t numEntriesU32, uint64_t hiddenBytesU64);
    template <bool HasSf>
    __aicore__ inline void LoadGatherTile(LocalTensor<uint8_t> tileBuf, const LocalTensor<int32_t>& indicesUb,
                                          uint32_t k, uint32_t batchLen, uint32_t numEntriesU32,
                                          uint32_t hiddenBytesU32, uint32_t sfBytesU32, uint32_t dataTileStride,
                                          uint32_t sfTileStride, uint32_t sfBaseOff);
    template <bool HasSf>
    __aicore__ inline void StoreGatherTile(LocalTensor<uint8_t> tileBuf, GM_ADDR batchStaging, uint32_t batchLen,
                                           uint32_t hiddenBytesU32, uint32_t sfBytesU32, uint32_t dataTileStride,
                                           uint32_t sfTileStride, uint32_t sfBaseOff, uint64_t hiddenBytesU64);
    template <bool HasSf>
    __aicore__ inline void ExchangeTokenWithLocalRead();
    template <bool HasSf>
    __aicore__ inline void RecvTokensFromPeers();
    template <bool HasSf>
    __aicore__ inline uint32_t RecvTokenChunk(GM_ADDR localWinBase, uint32_t srcRank, uint32_t subIdx, uint32_t myCount,
                                              int64_t sdispl, int64_t myStart, uint32_t totalReceived);
    __aicore__ inline void WriteNumRecv();
    template <bool HasSf>
    __aicore__ inline void ScatterSlotToOutput(GM_ADDR srcBase, GM_ADDR sfSrcBase, uint32_t gatherBase,
                                               uint32_t rowCount);
    __aicore__ inline void ScatterRowsPerToken(GM_ADDR srcBase, GM_ADDR dstBase, uint32_t rowBytes, uint32_t srcStride,
                                               uint32_t batchLen, const LocalTensor<uint32_t>& tokenIdxUb);
    template <bool HasSf>
    __aicore__ inline void ScatterRowsBatched(GM_ADDR dataSrc, GM_ADDR dataDst, GM_ADDR sfSrc, GM_ADDR sfDst,
                                              uint32_t dataRowBytes, uint32_t sfRowBytes, uint32_t srcStride,
                                              uint32_t batchLen, const LocalTensor<uint32_t>& tokenIdxUb);
    template <bool HasSf>
    __aicore__ inline void LoadScatterTile(LocalTensor<uint8_t> batchBuf, GM_ADDR dataSrc, GM_ADDR sfSrc, uint32_t j,
                                           uint32_t tileRows, uint32_t srcStride, uint32_t dataRowBytes,
                                           uint32_t sfRowBytes, uint32_t dataTileStride, uint32_t rowTileBytes,
                                           bool bulkLoad);
    template <bool HasSf>
    __aicore__ inline void StoreScatterTile(LocalTensor<uint8_t> batchBuf, GM_ADDR dataDst, GM_ADDR sfDst,
                                            const LocalTensor<uint32_t>& tokenIdxUb, uint32_t j, uint32_t tileRows,
                                            uint32_t dataRowBytes, uint32_t sfRowBytes, uint32_t dataTileStride,
                                            uint32_t rowTileBytes);
    __aicore__ inline void EnsureCachedTotalRecv();
    __aicore__ inline uint32_t CalcMyShareCount(uint32_t subIdx, uint32_t totalU32, uint32_t& myStart);
    __aicore__ inline void WaitAllStatusFlags(GM_ADDR statusWinBase, uint32_t expectCount);
    __aicore__ inline void ClearStatusFlags(GM_ADDR statusWinBase);
    __aicore__ inline GM_ADDR GetRemoteWinAddr(uint32_t dstRank, uint64_t offset);
    __aicore__ inline uint64_t GetCommHandle(uint32_t dstRank);
    __aicore__ inline int32_t ReadLocalCounter(GM_ADDR winBase, uint64_t counterOffset, uint32_t srcRank,
                                               uint32_t subIdx = 0U, bool useGroupSize = true);
    __aicore__ inline void WriteLocalCounter(GM_ADDR winBase, uint64_t counterOffset, uint32_t peerRank,
                                             uint32_t subIdx, bool useGroupSize, int32_t value);
    __aicore__ inline void PrefetchCreditCounter(uint32_t dstRank, uint64_t counterOffset, uint32_t subIdx,
                                                 bool useGroupSize);
    __aicore__ inline int32_t CompleteCreditCounter(uint64_t startTime, int tag);
    __aicore__ inline void RetireCreditCounter();
    __aicore__ inline void LoadSendCountsToUb();
    __aicore__ inline void LoadRecvCountsToUb();
    __aicore__ inline void LoadInt64ArrayToUb(GM_ADDR gmAddr);
    __aicore__ inline void LoadDedupCountsToUb(GM_ADDR gmAddr);

    TPipe* tpipe_{nullptr};
    GM_ADDR indicesGM_{nullptr};
    GM_ADDR fetchedGM_{nullptr};
    GM_ADDR permOutGM_{nullptr};
    GM_ADDR sendCountsOutGM_{nullptr};
    GM_ADDR recvCountsOutGM_{nullptr};
    GM_ADDR recvLocalEntryOutGM_{nullptr};
    GM_ADDR numRecvOutGM_{nullptr};
    GM_ADDR workspaceGM_{nullptr};
    __gm__ EngramCommContext* ctxPtr_{nullptr};

    uint32_t aivId_{0};
    uint32_t totalBlocks_{1};
    uint32_t rankId_{0};
    uint32_t numRanks_{0};
    uint32_t channelsPerRank_{1};
    int32_t numEntriesPerRank_{0};
    uint32_t numTokens_{0};
    uint32_t requestRows_{0};
    int64_t selfDstDispl_{0};
    uint32_t cachedHeads_{0};
    uint32_t headBase_{0};
    uint32_t localHeads_{0};
    uint32_t cachedPermStart_{UINT32_MAX};
    int64_t hiddenBytes_{0};
    uint64_t winSize_{0};
    uint64_t localStorageAddr_{0};

    uint64_t countFlagOffset_{0};
    uint64_t indicesWriteOffset_{0};
    uint64_t indicesReadOffset_{0};
    uint64_t tokenWriteOffset_{0};
    uint64_t tokenReadOffset_{0};
    uint64_t sendCountOffset_{0};
    uint64_t indicesDataOffset_{0};
    uint64_t tokenDataOffset_{0};

    uint64_t indicesSlotSize_{0};
    uint64_t tokenSlotSize_{0};
    uint32_t maxIndicesPerSlot_{0};
    uint32_t maxTokensPerSlot_{0};
    uint32_t stagingRingSlots_{0}; // 本核中转环槽数（workspace 按每槽 ENGRAM_SEND_CHUNK_ROWS 行申请），与 tiling 同源
    uint32_t sendChunkRows_{ENGRAM_SEND_CHUNK_ROWS};

    uint32_t numSendCores_{0};
    uint32_t numRecvCores_{0};
    uint32_t groupSize_{1};
    uint32_t totalSlots_{NUM_SLOTS};
    bool isSender_{false};
    bool isReceiver_{false};
    bool isFlagCore_{false};

    uint64_t ubSize_{0};

    GM_ADDR sdisplsGM_{0};
    GM_ADDR rdisplsGM_{0};
    GM_ADDR sortedIndicesGM_{0};
    GM_ADDR creditScratchGM_{0};
    GM_ADDR partialCountsGM_{0};
    GM_ADDR indicesReadyFlagGM_{0};
    GM_ADDR tokenStagingGM_{0};
    GM_ADDR reqPartialCountsGM_{0};
    GM_ADDR savedSendGM_{nullptr};
    GM_ADDR savedTotalsGM_{nullptr};
    GM_ADDR reqStartsGM_{0};
    GM_ADDR reqRepsGM_{0};
    GM_ADDR reqSendCountsGM_{0};
    GM_ADDR reqDedupSdisplsGM_{0};
    GM_ADDR recvPartialCountsGM_{0};
    GM_ADDR recvDedupCountsGM_{0};
    GM_ADDR recvDedupDisplsGM_{0};
    GM_ADDR recvDedupListGM_{0};
    int64_t stagingRows_{0};
    GM_ADDR stagingBase_{0};  // 本核私有中转区基址（aivId × stagingRows_ 行，环内按 slotIdx 索引）
    int64_t recvCapacity_{0}; // recv_local_entry 容量（tiling totalRecv），实际接收行数不得超过
    GM_ADDR fetchedSfGM_{nullptr};
    __gm__ uint8_t* sfTableGM_{nullptr};
    int64_t numSfPacks_{0};
    int64_t sfElemSize_{0};
    uint64_t sfBytes_{0};
    uint64_t rowStride_{0};
    GM_ADDR sortWorkspaceGm_{0};
    uint32_t sortNumTileData_{0U};
    uint32_t sortTmpUbSize_{0U};

    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, RELAY_BUFFER_NUM> relayQue_;
    int32_t mte2SEvt_{0};
    int32_t mte2SCntEvt_{0};
    TBuf<> indicesBuf_;
    TBuf<> hcommBuf_;
    EngramTrainSharedJetty sharedJetty_;
    bool useSharedJetty_{false};
    TBuf<> rankCountsBuf_;
    TBuf<> tokenIdxInRankBuf_;
    TBuf<> rankIDsBuf_;
    TBuf<> positionsBuf_;
    TBuf<> divisorBuf_;
    TBuf<> gatherTmpBuf_;
    TBuf<> maskBuf_;
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> partialCountsBuf_;
    TBuf<> creditBuf_;

    int64_t cachedTotalRecv_{-1};

    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    bool creditReadInFlight_{false};
    uint32_t indicesBatchSize_{0};
    uint32_t tileBytes_{TILE_BYTES};
};

__aicore__ inline void EngramFetchTrainArch35::TimeoutCheck(uint64_t startTime, int tag)
{
    uint64_t nowUs = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
    ascendc_assert((nowUs - startTime) < ENGRAM_TIMEOUT_US, "timeout, tag=%d, rankId=%u, aivId=%u, elapsed=%llu us\n",
                   tag, rankId_, aivId_, nowUs - startTime);
}

__aicore__ inline GM_ADDR EngramFetchTrainArch35::GetRemoteWinAddr(uint32_t dstRank, uint64_t offset)
{
    return (GM_ADDR)ctxPtr_->commBuffer[dstRank] + offset;
}

__aicore__ inline uint64_t EngramFetchTrainArch35::GetCommHandle(uint32_t dstRank)
{
    if (useSharedJetty_) {
        return 0U;
    }
    uint32_t channelIdx = aivId_ / numRanks_;
    if (channelIdx >= groupSize_) {
        channelIdx = 0U;
    }
    return ctxPtr_->hcommHandle[dstRank * channelsPerRank_ + channelIdx];
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::Init(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched,
                                                    GM_ADDR fetchedSf, GM_ADDR permOut, GM_ADDR sendCountsOut,
                                                    GM_ADDR recvCountsOut, GM_ADDR recvLocalEntryOut,
                                                    GM_ADDR numRecvOut, GM_ADDR workspaceGM, GM_ADDR localStorageAddr,
                                                    GM_ADDR sfTableAddr, TPipe* pipe,
                                                    const EngramFetchTilingData* tilingData)
{
    InitMembers<HasSf>(commContext, indices, fetched, fetchedSf, permOut, sendCountsOut, recvCountsOut,
                       recvLocalEntryOut, numRecvOut, workspaceGM, localStorageAddr, sfTableAddr, pipe, tilingData);
    InitWinLayout();
    InitCoreRoles();
    InitWorkspaceLayout(tilingData);
    InitUbBuffers();
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::InitMembers(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched,
                                                           GM_ADDR fetchedSf, GM_ADDR permOut, GM_ADDR sendCountsOut,
                                                           GM_ADDR recvCountsOut, GM_ADDR recvLocalEntryOut,
                                                           GM_ADDR numRecvOut, GM_ADDR workspaceGM,
                                                           GM_ADDR localStorageAddr, GM_ADDR sfTableAddr, TPipe* pipe,
                                                           const EngramFetchTilingData* tilingData)
{
    tpipe_ = pipe;
    indicesGM_ = indices;
    fetchedGM_ = fetched;
    fetchedSfGM_ = fetchedSf;
    permOutGM_ = permOut;
    sendCountsOutGM_ = sendCountsOut;
    recvCountsOutGM_ = recvCountsOut;
    recvLocalEntryOutGM_ = recvLocalEntryOut;
    numRecvOutGM_ = numRecvOut;
    workspaceGM_ = workspaceGM;
    aivId_ = GetBlockIdx();
    totalBlocks_ = GetBlockNum();
    if (totalBlocks_ < EngramWindow::FETCH_MIN_AIV_CORES) {
        AscendC::printf("Engram: training requires at least %u AIV cores, got %u\n", EngramWindow::FETCH_MIN_AIV_CORES,
                        totalBlocks_);
        AscendC::Trap();
    }

    if (totalBlocks_ > tilingData->aivNum) {
        AscendC::printf("Engram train AIV count exceeds workspace capacity: blocks=%u, tiling=%u\n", totalBlocks_,
                        tilingData->aivNum);
        AscendC::Trap();
    }
    InitCommContext(commContext, tilingData->rankSize);
    InitTilingScalars(tilingData);

    AscendC::GlobalTensor<int64_t> localStorageTensor;
    localStorageTensor.SetGlobalBuffer((__gm__ int64_t*)localStorageAddr);
    localStorageAddr_ = static_cast<uint64_t>(localStorageTensor.GetValue(0));

    InitSfMembers<HasSf>(sfTableAddr, tilingData);
    DeriveSendCoreLayout();
}

__aicore__ inline void EngramFetchTrainArch35::InitCommContext(GM_ADDR commContext, uint32_t expectedRanks)
{
    ctxPtr_ = (__gm__ EngramCommContext*)commContext;
    rankId_ = ctxPtr_->rankId;
    numRanks_ = ctxPtr_->rankSize;
    CheckEngramRanks(rankId_, numRanks_, expectedRanks, HCCL_MAX_RANK_SIZE);
    const uint32_t channels = ctxPtr_->channelsPerRank;
    useSharedJetty_ = (channels & ENGRAM_TRAIN_SHARED_JETTY_FLAG) != 0U;
    channelsPerRank_ = channels & ~ENGRAM_TRAIN_SHARED_JETTY_FLAG;
    if (channelsPerRank_ == 0) {
        channelsPerRank_ = 1;
    }
}

__aicore__ inline void EngramFetchTrainArch35::InitTilingScalars(const EngramFetchTilingData* tilingData)
{
    numEntriesPerRank_ = tilingData->numEntriesPerRank;
    numTokens_ = static_cast<uint32_t>(tilingData->numTokens);
    requestRows_ = numTokens_;
    hiddenBytes_ = tilingData->hiddenBytes;
    ubSize_ = tilingData->ubSize;
    winSize_ = tilingData->commBufferSize;
    sortNumTileData_ = tilingData->sortNumTileData;
    sortTmpUbSize_ = tilingData->sortTmpUbSize;
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::InitSfMembers(GM_ADDR sfTableAddr,
                                                             const EngramFetchTilingData* tilingData)
{
    numSfPacks_ = tilingData->numSfPacks;
    sfElemSize_ = tilingData->sfElemSize;
    sfBytes_ = static_cast<uint64_t>(numSfPacks_) * static_cast<uint64_t>(sfElemSize_);
    if (sfTableAddr != nullptr && numSfPacks_ > 0) {
        AscendC::GlobalTensor<int64_t> sfAddrTensor;
        sfAddrTensor.SetGlobalBuffer((__gm__ int64_t*)sfTableAddr);
        sfTableGM_ = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sfAddrTensor.GetValue(0)));
    }
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    RegisterEngramTrainingTables<HasSf>(localStorageAddr_, reinterpret_cast<uint64_t>(sfTableGM_), numEntriesPerRank_,
                                        hiddenBytes_, sfBytes_);
    RegisterEngramWindows(ctxPtr_->commBuffer, rankId_, numRanks_, winSize_);
#endif
    rowStride_ = HasSf ? (static_cast<uint64_t>(hiddenBytes_) + sfBytes_) : static_cast<uint64_t>(hiddenBytes_);
}

__aicore__ inline void EngramFetchTrainArch35::DeriveSendCoreLayout()
{
    numSendCores_ = EngramWindow::FetchSendCores(totalBlocks_);
    if (numSendCores_ >= numRanks_) {
        numSendCores_ = (numSendCores_ / numRanks_) * numRanks_;
    }
    groupSize_ = EngramWindow::FetchGroups(numSendCores_, numRanks_);
    if (groupSize_ > channelsPerRank_) {
        groupSize_ = channelsPerRank_;
    }
    totalSlots_ = groupSize_;
}

__aicore__ inline void EngramFetchTrainArch35::InitWinLayout()
{
    // 保留区第一个块供反向跨 rank 屏障使用，第二个块供正向 count-flag 使用。
    const auto layout = EngramWindow::FetchLayout(winSize_, numRanks_, groupSize_, rowStride_);
    countFlagOffset_ = layout.header.countFlagOffset;
    indicesWriteOffset_ = layout.header.indicesWriteOffset;
    indicesReadOffset_ = layout.header.indicesReadOffset;
    tokenWriteOffset_ = layout.header.tokenWriteOffset;
    tokenReadOffset_ = layout.header.tokenReadOffset;
    sendCountOffset_ = layout.header.sendCountOffset;
    indicesDataOffset_ = layout.header.indicesDataOffset;
    tokenDataOffset_ = indicesDataOffset_ + layout.indexArea;
    indicesSlotSize_ = layout.indexSlotBytes;
    tokenSlotSize_ = layout.tokenSlotBytes;
    maxIndicesPerSlot_ = layout.indicesPerSlot;
    maxTokensPerSlot_ = layout.rowsPerSlot;

    CheckEngramFetchSlots(maxIndicesPerSlot_, maxTokensPerSlot_);
}

__aicore__ inline void EngramFetchTrainArch35::InitCoreRoles()
{
    numRecvCores_ = totalBlocks_ - numSendCores_;
    isSender_ = aivId_ < numSendCores_;
    isReceiver_ = aivId_ >= numSendCores_;
    isFlagCore_ = (aivId_ == totalBlocks_ - 1U);
}

__aicore__ inline void EngramFetchTrainArch35::InitHcommAndPipe()
{
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    LocalTensor<uint8_t> hcommTensor = hcommBuf_.Get<uint8_t>();
    const int32_t hcommRet = hcomm_.Init(hcommTensor, HCOMM_INIT_SIZE);
    ENGRAM_COMM_CHECK(hcommRet == AscendC::HCOMM_SUCCESS, "Engram train Hcomm Init failed: ret=%d, rank=%u, aiv=%u\n",
                      hcommRet, rankId_, aivId_);
    if (useSharedJetty_) {
        sharedJetty_.Init(*tpipe_, hcomm_, ctxPtr_, aivId_);
    }

    tpipe_->InitBuffer(relayQue_, RELAY_BUFFER_NUM, tileBytes_);
    mte2SEvt_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    mte2SCntEvt_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
}

// Ceil 的参数可能窄化到 uint32，GM 地址和字节对齐统一使用 64 位。
__aicore__ inline static uint64_t AlignFetchWorkspace(uint64_t bytes)
{
    return (bytes + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
}

__aicore__ inline void EngramFetchTrainArch35::InitWorkspaceLayout(const EngramFetchTilingData* tilingData)
{
    uint64_t wsOffset = 0;
    sdisplsGM_ = workspaceGM_ + wsOffset;
    wsOffset += AlignFetchWorkspace(numRanks_ * sizeof(int64_t));
    rdisplsGM_ = workspaceGM_ + wsOffset;
    wsOffset += AlignFetchWorkspace(numRanks_ * sizeof(int64_t));
    sortedIndicesGM_ = workspaceGM_ + wsOffset;
    wsOffset += AlignFetchWorkspace(static_cast<uint64_t>(numTokens_) * sizeof(int32_t));

    creditScratchGM_ = workspaceGM_ + wsOffset;
    wsOffset += static_cast<uint64_t>(tilingData->aivNum) * UB_ALIGN;
    partialCountsGM_ = workspaceGM_ + wsOffset;
    wsOffset += static_cast<uint64_t>(tilingData->aivNum) * static_cast<uint64_t>(numRanks_) * sizeof(int32_t);
    indicesReadyFlagGM_ = workspaceGM_ + wsOffset;
    wsOffset += AlignFetchWorkspace(static_cast<uint64_t>(numRanks_) * sizeof(int32_t));

    stagingRingSlots_ = tilingData->stagingRingSlots;
    ascendc_assert(stagingRingSlots_ > 0U, "staging ring slots is 0, rankId=%u, aivId=%u", rankId_, aivId_);
    uint32_t destPerCore = 1U;
    if (numRanks_ > numSendCores_) {
        destPerCore = (numRanks_ + numSendCores_ - 1U) / numSendCores_;
    }
    stagingRows_ = static_cast<int64_t>(destPerCore) * static_cast<int64_t>(stagingRingSlots_) *
                   static_cast<int64_t>(ENGRAM_SEND_CHUNK_ROWS);
    recvCapacity_ = tilingData->totalRecv;
    tokenStagingGM_ = workspaceGM_ + wsOffset;
    wsOffset += static_cast<uint64_t>(numSendCores_) * static_cast<uint64_t>(stagingRows_) * rowStride_;
    stagingBase_ = tokenStagingGM_ + static_cast<uint64_t>(aivId_) * static_cast<uint64_t>(stagingRows_) * rowStride_;
    wsOffset = AlignFetchWorkspace(wsOffset);

    uint64_t dedupPartialBytes =
        AlignFetchWorkspace(static_cast<uint64_t>(tilingData->aivNum) * numRanks_ * sizeof(int32_t));
    uint64_t numTokensBytes = AlignFetchWorkspace(static_cast<uint64_t>(numTokens_) * sizeof(int32_t));
    uint64_t countVecBytes = AlignFetchWorkspace(static_cast<uint64_t>(numRanks_) * sizeof(int32_t));
    uint64_t displVecBytes = AlignFetchWorkspace(static_cast<uint64_t>(numRanks_) * sizeof(int64_t));
    uint64_t recvListBytes = AlignFetchWorkspace(static_cast<uint64_t>(recvCapacity_) * sizeof(int32_t));
    reqPartialCountsGM_ = workspaceGM_ + wsOffset;
    wsOffset += dedupPartialBytes;
    if (tilingData->saveRuns != 0U) {
        const auto layout = GetEngramRunLayout(numTokens_, numRanks_, recvCapacity_);
        reqStartsGM_ = permOutGM_ + layout.starts * sizeof(int32_t);
        savedSendGM_ = permOutGM_ + layout.send * sizeof(int32_t);
        recvDedupCountsGM_ = permOutGM_ + layout.recv * sizeof(int32_t);
        savedTotalsGM_ = permOutGM_ + layout.totals * sizeof(int32_t);
        recvDedupListGM_ = permOutGM_ + layout.entries * sizeof(int32_t);
    } else {
        reqStartsGM_ = workspaceGM_ + wsOffset;
        wsOffset += numTokensBytes;
    }
    reqRepsGM_ = workspaceGM_ + wsOffset;
    wsOffset += numTokensBytes;
    reqSendCountsGM_ = workspaceGM_ + wsOffset;
    wsOffset += countVecBytes;
    reqDedupSdisplsGM_ = workspaceGM_ + wsOffset;
    wsOffset += displVecBytes;
    recvPartialCountsGM_ = workspaceGM_ + wsOffset;
    wsOffset += dedupPartialBytes;
    if (tilingData->saveRuns == 0U) {
        recvDedupCountsGM_ = workspaceGM_ + wsOffset;
        wsOffset += countVecBytes;
    }
    recvDedupDisplsGM_ = workspaceGM_ + wsOffset;
    wsOffset += displVecBytes;
    if (tilingData->saveRuns == 0U) {
        recvDedupListGM_ = workspaceGM_ + wsOffset;
        wsOffset += recvListBytes;
    }

    // SortLib owns the final workspace region. The host reserves all six segments.
    sortWorkspaceGm_ = workspaceGM_ + AlignFetchWorkspace(wsOffset);
}

__aicore__ inline void EngramFetchTrainArch35::InitUbBuffers()
{
    const auto plan = EngramWindow::PlanFetchUb(ubSize_, numRanks_, totalBlocks_, numTokens_, useSharedJetty_,
                                                ENGRAM_SEND_CHUNK_ROWS);
    if (plan.requiredBytes > ubSize_) {
        AscendC::printf("Engram train UB overflow: required=%llu, available=%llu, ranks=%u, blocks=%u, shared=%d\n",
                        static_cast<unsigned long long>(plan.requiredBytes), static_cast<unsigned long long>(ubSize_),
                        numRanks_, totalBlocks_, static_cast<int32_t>(useSharedJetty_));
        AscendC::Trap();
        return;
    }
    indicesBatchSize_ = plan.batchSize;
    sendChunkRows_ = plan.sendChunkRows;
    const uint64_t sendRingRows = static_cast<uint64_t>(stagingRingSlots_) * sendChunkRows_;
    if (maxTokensPerSlot_ > sendRingRows) {
        maxTokensPerSlot_ = static_cast<uint32_t>(sendRingRows);
        CheckEngramFetchSlots(maxIndicesPerSlot_, maxTokensPerSlot_);
    }
    InitHcommAndPipe();
    tpipe_->InitBuffer(rankCountsBuf_, plan.countsBytes);
    tpipe_->InitBuffer(statusBuf_, plan.statusBytes);
    tpipe_->InitBuffer(tempBuf_, plan.tempBytes);
    tpipe_->InitBuffer(partialCountsBuf_, plan.partialCountsBytes);
    tpipe_->InitBuffer(creditBuf_, UB_ALIGN);
    tpipe_->InitBuffer(indicesBuf_, plan.indexBytes);
    tpipe_->InitBuffer(tokenIdxInRankBuf_, plan.indexBytes);
    tpipe_->InitBuffer(rankIDsBuf_, plan.compareBytes);
    tpipe_->InitBuffer(positionsBuf_, plan.compareBytes);
    tpipe_->InitBuffer(divisorBuf_, plan.compareBytes);
    tpipe_->InitBuffer(gatherTmpBuf_, plan.compareBytes);
    tpipe_->InitBuffer(maskBuf_, plan.maskBytes);
}

__aicore__ inline void EngramFetchTrainArch35::InitFlagsAndCounters()
{
    if (aivId_ == 0) {
        LocalTensor<int32_t> zeroLocal = statusBuf_.Get<int32_t>();
        uint32_t flagCount = Ceil(numRanks_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN / sizeof(int32_t);
        Duplicate<int32_t>(zeroLocal, 0, flagCount);
        EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<int32_t> indicesFlagInit;
        indicesFlagInit.SetGlobalBuffer((__gm__ int32_t*)indicesReadyFlagGM_);
        DataCopy(indicesFlagInit, zeroLocal, flagCount);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();

        uint32_t counterInts = numRanks_ * STATE_OFFSET / sizeof(int32_t);
        Duplicate<int32_t>(zeroLocal, 0, counterInts);
        EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();
        GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
        GlobalTensor<int32_t> counterGM;
        counterGM.SetGlobalBuffer((__gm__ int32_t*)(localWinBase + indicesWriteOffset_));
        DataCopy(counterGM, zeroLocal, counterInts);
        counterGM.SetGlobalBuffer((__gm__ int32_t*)(localWinBase + indicesReadOffset_));
        DataCopy(counterGM, zeroLocal, counterInts);
        for (uint32_t g = 0; g < groupSize_; g++) {
            uint64_t off = static_cast<uint64_t>(g) * static_cast<uint64_t>(counterInts) * sizeof(int32_t);
            counterGM.SetGlobalBuffer((__gm__ int32_t*)(localWinBase + tokenWriteOffset_ + off));
            DataCopy(counterGM, zeroLocal, counterInts);
            counterGM.SetGlobalBuffer((__gm__ int32_t*)(localWinBase + tokenReadOffset_ + off));
            DataCopy(counterGM, zeroLocal, counterInts);
        }
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void EngramFetchTrainArch35::WaitAllStatusFlags(GM_ADDR statusWinBase, uint32_t expectCount)
{
    int32_t compareFlag = static_cast<int32_t>(expectCount);
    uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
    LocalTensor<int32_t> flagLocal = statusBuf_.Get<int32_t>();
    uint32_t flagCount = numRanks_ * STATE_OFFSET / sizeof(int32_t);

    GlobalTensor<int32_t> flagGM;
    flagGM.SetGlobalBuffer((__gm__ int32_t*)statusWinBase);

    int32_t sumOfFlag = 0;
    while (sumOfFlag != compareFlag) {
        DataCopy(flagLocal, flagGM, flagCount);
        EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

        sumOfFlag = 0;
        for (uint32_t i = 0; i < numRanks_; i++) {
            sumOfFlag += flagLocal.GetValue(i * STATE_OFFSET / sizeof(int32_t));
        }
        TimeoutCheck(startTime, STATUS_FLAGS_TIME_CHECK);
    }
}

__aicore__ inline void EngramFetchTrainArch35::ClearStatusFlags(GM_ADDR statusWinBase)
{
    LocalTensor<int32_t> cleanTensor = statusBuf_.Get<int32_t>();
    Duplicate<int32_t>(cleanTensor, 0, numRanks_ * STATE_OFFSET / sizeof(int32_t));
    EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();

    GlobalTensor<int32_t> statusGM;
    statusGM.SetGlobalBuffer((__gm__ int32_t*)statusWinBase);
    DataCopy(statusGM, cleanTensor, numRanks_ * STATE_OFFSET / sizeof(int32_t));
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::SendCountPhase()
{
    SendCountToPeers();
    sharedJetty_.Drain();
    GatherRecvCounts();
    SyncAll<true>();
}

__aicore__ inline void EngramFetchTrainArch35::SendCountToPeers()
{
    if (!isSender_ || aivId_ >= numRanks_) {
        return;
    }
    // ComputeSdisplsLocal left a dense copy on each core. Remote writes still use the padded GM slots.
    LocalTensor<int32_t> sendCountsUb = rankCountsBuf_.Get<int32_t>();
    for (uint32_t dstRank = aivId_; dstRank < numRanks_; dstRank += numSendCores_) {
        GM_ADDR remoteSendCountAddr = GetRemoteWinAddr(dstRank, sendCountOffset_) + rankId_ * STATE_OFFSET;
        GM_ADDR remoteFlagAddr = GetRemoteWinAddr(dstRank, countFlagOffset_) + rankId_ * STATE_OFFSET;

        if (dstRank == rankId_) {
            LocalTensor<int32_t> valLocal = statusBuf_.Get<int32_t>();
            valLocal.SetValue(0, sendCountsUb.GetValue(dstRank));
            EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
            GlobalTensor<int32_t> sendCountGM;
            sendCountGM.SetGlobalBuffer((__gm__ int32_t*)remoteSendCountAddr);
            DataCopyParams valParams = {1U, static_cast<uint16_t>(sizeof(int32_t)), 0U, 0U};
            DataCopyPad(sendCountGM, valLocal, valParams);

            LocalTensor<int32_t> flagLocal = rankIDsBuf_.Get<int32_t>();
            Duplicate<int32_t>(flagLocal, 1, STATE_OFFSET / sizeof(int32_t));
            EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();
            GlobalTensor<int32_t> flagGM;
            flagGM.SetGlobalBuffer((__gm__ int32_t*)remoteFlagAddr);
            DataCopy(flagGM, flagLocal, STATE_OFFSET / sizeof(int32_t));
            EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        } else {
            uint64_t handle = GetCommHandle(dstRank);
            GM_ADDR countSrcAddr = sendCountsOutGM_ + dstRank * UB_ALIGN;

            int32_t ret = useSharedJetty_ ? sharedJetty_.WriteNotify(dstRank, remoteSendCountAddr, countSrcAddr,
                                                                     sizeof(int32_t), remoteFlagAddr, 1, true) :
                                            hcomm_.WriteWithNotifyNbi(handle, remoteSendCountAddr, countSrcAddr,
                                                                      sizeof(int32_t), remoteFlagAddr, 1);
            ENGRAM_COMM_CHECK(ret == 0, "WriteWithNotifyNbi failed, ret=%d, tag=SendCount, rankId=%u, dstRank=%u\n",
                              ret, rankId_, dstRank);
        }
    }
}

__aicore__ inline void EngramFetchTrainArch35::GatherRecvCounts()
{
    if (!isFlagCore_) {
        return;
    }

    GM_ADDR localFlagBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_] + countFlagOffset_;
    WaitAllStatusFlags(localFlagBase, numRanks_);

    LocalTensor<int32_t> countAllLocal = statusBuf_.Get<int32_t>();
    LocalTensor<int32_t> recvCountsUb = rankCountsBuf_.Get<int32_t>();
    LocalTensor<int64_t> rdisplsUb = tempBuf_.Get<int64_t>();

    GM_ADDR countBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_] + sendCountOffset_;
    GlobalTensor<int32_t> countAllGM;
    countAllGM.SetGlobalBuffer((__gm__ int32_t*)countBase);
    DataCopy(countAllLocal, countAllGM, numRanks_ * STATE_OFFSET / sizeof(int32_t));
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    int64_t rSum = 0;
    for (uint32_t r = 0; r < numRanks_; r++) {
        int32_t recvCount = countAllLocal.GetValue(r * STATE_OFFSET / sizeof(int32_t));
        CheckEngramCountPrefix(recvCount, rSum + recvCount, recvCapacity_);
        recvCountsUb.SetValue(r, recvCount);
        rdisplsUb.SetValue(r, rSum);
        rSum += static_cast<int64_t>(recvCount);
    }
    cachedTotalRecv_ = rSum;

    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> recvCountsOutGM;
    recvCountsOutGM.SetGlobalBuffer((__gm__ int32_t*)recvCountsOutGM_);
    DataCopyParams recvParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
    DataCopyPad(recvCountsOutGM, recvCountsUb, recvParams);

    GlobalTensor<int64_t> rdisplsOutGM;
    rdisplsOutGM.SetGlobalBuffer((__gm__ int64_t*)rdisplsGM_);
    DataCopyParams rdisplParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int64_t)), 0U, 0U};
    DataCopyPad(rdisplsOutGM, rdisplsUb, rdisplParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();

    ClearStatusFlags(localFlagBase);
}

__aicore__ inline int32_t EngramFetchTrainArch35::ReadLocalCounter(GM_ADDR winBase, uint64_t counterOffset,
                                                                   uint32_t srcRank, uint32_t subIdx, bool useGroupSize)
{
    uint64_t rankStride = useGroupSize ? (STATE_OFFSET * groupSize_) : STATE_OFFSET;
    GM_ADDR counterAddr = winBase + counterOffset + srcRank * rankStride + subIdx * STATE_OFFSET;
    GlobalTensor<int32_t> counterGM;
    counterGM.SetGlobalBuffer((__gm__ int32_t*)counterAddr);
    LocalTensor<int32_t> counterLocal = statusBuf_.Get<int32_t>();
    DataCopy(counterLocal, counterGM, UB_ALIGN / sizeof(int32_t));
    AscendC::SetFlag<HardEvent::MTE2_S>(mte2SCntEvt_);
    AscendC::WaitFlag<HardEvent::MTE2_S>(mte2SCntEvt_);
    return counterLocal.GetValue(0);
}

__aicore__ inline void EngramFetchTrainArch35::WriteLocalCounter(GM_ADDR winBase, uint64_t counterOffset,
                                                                 uint32_t peerRank, uint32_t subIdx, bool useGroupSize,
                                                                 int32_t value)
{
    LocalTensor<int32_t> valLocal = creditBuf_.Get<int32_t>();
    valLocal.SetValue(0, value);
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();

    uint64_t rankStride = useGroupSize ? (STATE_OFFSET * groupSize_) : STATE_OFFSET;
    GM_ADDR counterAddr = winBase + counterOffset + peerRank * rankStride + subIdx * STATE_OFFSET;
    GlobalTensor<int32_t> counterGM;
    counterGM.SetGlobalBuffer((__gm__ int32_t*)counterAddr);
    DataCopyParams valParams = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
    DataCopyPad(counterGM, valLocal, valParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::PrefetchCreditCounter(uint32_t dstRank, uint64_t counterOffset,
                                                                     uint32_t subIdx, bool useGroupSize)
{
    if (creditReadInFlight_) {
        return;
    }

    GM_ADDR scratchAddr = creditScratchGM_ + static_cast<uint64_t>(aivId_) * UB_ALIGN;
    LocalTensor<int32_t> sentinelLocal = creditBuf_.Get<int32_t>();
    sentinelLocal.SetValue(0, CREDIT_READ_SENTINEL);
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> scratchGM;
    scratchGM.SetGlobalBuffer((__gm__ int32_t*)scratchAddr);
    DataCopyParams sentinelParams = {1U, static_cast<uint16_t>(UB_ALIGN), 0U, 0U};
    DataCopyPad(scratchGM, sentinelLocal, sentinelParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();

    uint64_t rankStride = useGroupSize ? (STATE_OFFSET * groupSize_) : STATE_OFFSET;
    GM_ADDR remoteCounterAddr = GetRemoteWinAddr(dstRank, counterOffset) + rankId_ * rankStride + subIdx * STATE_OFFSET;
    uint64_t handle = GetCommHandle(dstRank);
    int32_t ret = useSharedJetty_ ? sharedJetty_.ReadCredit(dstRank, scratchAddr, remoteCounterAddr, sizeof(int32_t)) :
                                    hcomm_.ReadNbi(handle, scratchAddr, remoteCounterAddr, sizeof(int32_t));
    ENGRAM_COMM_CHECK(ret == 0, "CreditRead launch failed, ret=%d, rankId=%u, dstRank=%u\n", ret, rankId_, dstRank);
    creditReadInFlight_ = true;
}

__aicore__ inline int32_t EngramFetchTrainArch35::CompleteCreditCounter(uint64_t startTime, int tag)
{
    GM_ADDR scratchAddr = creditScratchGM_ + static_cast<uint64_t>(aivId_) * UB_ALIGN;
    GlobalTensor<int32_t> scratchGM;
    scratchGM.SetGlobalBuffer((__gm__ int32_t*)scratchAddr);
    LocalTensor<int32_t> creditLocal = creditBuf_.Get<int32_t>();
    int32_t value = CREDIT_READ_SENTINEL;
    while (value == CREDIT_READ_SENTINEL) {
        DataCopyExtParams cpParams{1U, static_cast<uint32_t>(UB_ALIGN), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
        DataCopyPad(creditLocal, scratchGM, cpParams, cpPad);
        AscendC::SetFlag<HardEvent::MTE2_S>(mte2SCntEvt_);
        AscendC::WaitFlag<HardEvent::MTE2_S>(mte2SCntEvt_);
        value = creditLocal.GetValue(0);
        TimeoutCheck(startTime, tag);
    }
    creditReadInFlight_ = false;
    return value;
}

__aicore__ inline void EngramFetchTrainArch35::RetireCreditCounter()
{
    if (!creditReadInFlight_) {
        return;
    }
    uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
    (void)CompleteCreditCounter(startTime, RETIRE_CREDIT_COUNTER_TIME_CHECK);
}

__aicore__ inline void EngramFetchTrainArch35::LoadSendCountsToUb()
{
    LocalTensor<int32_t> ub = statusBuf_.Get<int32_t>();
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer((__gm__ int32_t*)sendCountsOutGM_);
    DataCopy(ub, gm, numRanks_ * UB_ALIGN / sizeof(int32_t));
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
}

__aicore__ inline void EngramFetchTrainArch35::LoadRecvCountsToUb()
{
    LocalTensor<int32_t> ub = rankCountsBuf_.Get<int32_t>();
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer((__gm__ int32_t*)recvCountsOutGM_);
    DataCopyExtParams cpParams{1U, numRanks_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(ub, gm, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
}

__aicore__ inline void EngramFetchTrainArch35::LoadInt64ArrayToUb(GM_ADDR gmAddr)
{
    LocalTensor<int64_t> ub = tempBuf_.Get<int64_t>();
    GlobalTensor<int64_t> gm;
    gm.SetGlobalBuffer((__gm__ int64_t*)gmAddr);
    DataCopyExtParams cpParams{1U, numRanks_ * static_cast<uint32_t>(sizeof(int64_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int64_t> cpPad{false, 0, 0, 0};
    DataCopyPad(ub, gm, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
}

__aicore__ inline void EngramFetchTrainArch35::LoadDedupCountsToUb(GM_ADDR gmAddr)
{
    LocalTensor<int32_t> ub = rankCountsBuf_.Get<int32_t>();
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer((__gm__ int32_t*)gmAddr);
    DataCopyExtParams cpParams{1U, numRanks_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(ub, gm, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
}

__aicore__ inline void EngramFetchTrainArch35::ExchangeIndices()
{
    SendIndicesToPeers();
    RecvIndicesFromPeers();
}

__aicore__ inline void EngramFetchTrainArch35::SendIndicesToPeers()
{
    if (!isSender_ || aivId_ >= numRanks_) {
        return;
    }

    GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
    LoadSendCountsToUb();
    LocalTensor<int32_t> sendCountsUb = statusBuf_.Get<int32_t>();
    LoadInt64ArrayToUb(sdisplsGM_);
    LocalTensor<int64_t> sdisplsUb = tempBuf_.Get<int64_t>();

    for (uint32_t dstRank = aivId_; dstRank < numRanks_; dstRank += numSendCores_) {
        int32_t sendCount = sendCountsUb.GetValue(dstRank * UB_ALIGN / sizeof(int32_t));
        int64_t sdispl = sdisplsUb.GetValue(dstRank);

        if (dstRank == rankId_) {
            SendIndicesLocal(sendCount, sdispl, localWinBase);
            continue;
        }
        SendIndicesRemote(dstRank, sendCount, sdispl, localWinBase);
    }
}

__aicore__ inline void EngramFetchTrainArch35::SendIndicesLocal(int32_t sendCount, int64_t sdispl, GM_ADDR localWinBase)
{
    if (sendCount > 0) {
        GM_ADDR rDisplSlot = rdisplsGM_ + rankId_ * sizeof(int64_t);
        GlobalTensor<int64_t> rDisplSlotGM;
        rDisplSlotGM.SetGlobalBuffer((__gm__ int64_t*)rDisplSlot);
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(rDisplSlotGM);
        int64_t rdispl = rDisplSlotGM.GetValue(0);
        LocalCopySlice(recvLocalEntryOutGM_ + static_cast<uint64_t>(rdispl) * sizeof(int32_t),
                       sortedIndicesGM_ + static_cast<uint64_t>(sdispl) * sizeof(int32_t),
                       static_cast<uint64_t>(sendCount) * sizeof(int32_t));
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();

        LocalTensor<int32_t> flagLocal = statusBuf_.Get<int32_t>();
        flagLocal.SetValue(0, 1);
        EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
        GM_ADDR flagAddr = indicesReadyFlagGM_ + static_cast<uint64_t>(rankId_) * sizeof(int32_t);
        GlobalTensor<int32_t> flagGM;
        flagGM.SetGlobalBuffer((__gm__ int32_t*)flagAddr);
        DataCopyParams flagParams = {1U, static_cast<uint16_t>(sizeof(int32_t)), 0U, 0U};
        DataCopyPad(flagGM, flagLocal, flagParams);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void EngramFetchTrainArch35::SendIndicesRemote(uint32_t dstRank, int32_t sendCount, int64_t sdispl,
                                                                 GM_ADDR localWinBase)
{
    uint64_t handle = GetCommHandle(dstRank);
    uint32_t totalSent = 0;
    uint32_t localWriteCnt = 0;
    int32_t remoteReadCnt = 0;

    while (totalSent < static_cast<uint32_t>(sendCount)) {
        if (totalBlocks_ > 1U) {
            uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
            if (!creditReadInFlight_ && localWriteCnt + 1U >= static_cast<uint32_t>(remoteReadCnt) + NUM_SLOTS) {
                PrefetchCreditCounter(dstRank, indicesReadOffset_, 0U, false);
            }
            while (localWriteCnt >= static_cast<uint32_t>(remoteReadCnt) &&
                   localWriteCnt - static_cast<uint32_t>(remoteReadCnt) >= NUM_SLOTS) {
                PrefetchCreditCounter(dstRank, indicesReadOffset_, 0U, false);
                remoteReadCnt = CompleteCreditCounter(startTime, SEND_INDICES_REMOTE_TIME_CHECK);
                TimeoutCheck(startTime, SEND_INDICES_REMOTE_TIME_CHECK);
            }
        }

        uint32_t remaining = static_cast<uint32_t>(sendCount) - totalSent;
        uint32_t chunkLen = (remaining > maxIndicesPerSlot_) ? maxIndicesPerSlot_ : remaining;
        ascendc_assert(chunkLen != 0U, "ExchangeIndices chunkLen is 0");

        uint64_t slotOffset = indicesDataOffset_ + rankId_ * NUM_SLOTS * indicesSlotSize_ +
                              (localWriteCnt % NUM_SLOTS) * indicesSlotSize_;
        GM_ADDR remoteSlotAddr = GetRemoteWinAddr(dstRank, slotOffset);
        GM_ADDR srcAddr = sortedIndicesGM_ + (sdispl + totalSent) * sizeof(int32_t);

        GM_ADDR remoteCounterAddr = GetRemoteWinAddr(dstRank, indicesWriteOffset_) + rankId_ * STATE_OFFSET;
        const uint64_t notify = static_cast<uint64_t>(localWriteCnt + 1);
        const uint64_t bytes = chunkLen * sizeof(int32_t);
        int32_t ret = useSharedJetty_ ?
                          sharedJetty_.WriteForwardData(dstRank, remoteSlotAddr, srcAddr, bytes, remoteCounterAddr,
                                                        notify, chunkLen == remaining) :
                          hcomm_.WriteWithNotifyNbi<true, PIPE_S, PIPE_MTE3, URMA_NO_CQE_FENCE_CFG>(
                              handle, remoteSlotAddr, srcAddr, bytes, remoteCounterAddr, notify);
        ENGRAM_COMM_CHECK(ret == 0, "WriteWithNotifyNbi failed, ret=%d, tag=ExIdx_data, rankId=%u, dstRank=%u\n", ret,
                          rankId_, dstRank);

        localWriteCnt++;
        totalSent += chunkLen;
    }
    sharedJetty_.Submit();
    RetireCreditCounter();
}

__aicore__ inline void EngramFetchTrainArch35::RecvIndicesFromPeer(GM_ADDR localWinBase, uint32_t srcRank,
                                                                   int32_t recvCount, int64_t rdispl)
{
    uint32_t totalReceived = 0;
    uint32_t localReadCnt = 0;
    while (totalReceived < static_cast<uint32_t>(recvCount)) {
        uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
        int32_t remoteWriteCnt = ReadLocalCounter(localWinBase, indicesWriteOffset_, srcRank, 0U, false);
        while (remoteWriteCnt <= 0 || static_cast<uint32_t>(remoteWriteCnt) <= localReadCnt) {
            remoteWriteCnt = ReadLocalCounter(localWinBase, indicesWriteOffset_, srcRank, 0U, false);
            TimeoutCheck(startTime, RECV_INDICES_FROM_PEER_TIME_CHECK);
        }
        uint32_t availableSlots = static_cast<uint32_t>(remoteWriteCnt) - localReadCnt;
        if (availableSlots > NUM_SLOTS) {
            availableSlots = NUM_SLOTS;
        }
        uint32_t slotIdxStart = localReadCnt % NUM_SLOTS;
        uint32_t contiguousSlots = NUM_SLOTS - slotIdxStart;
        if (contiguousSlots > availableSlots) {
            contiguousSlots = availableSlots;
        }
        uint32_t remaining = static_cast<uint32_t>(recvCount) - totalReceived;
        uint32_t availableItems = contiguousSlots * maxIndicesPerSlot_;
        uint32_t readItems = (remaining < availableItems) ? remaining : availableItems;
        uint64_t slotOffset =
            indicesDataOffset_ + srcRank * NUM_SLOTS * indicesSlotSize_ + slotIdxStart * indicesSlotSize_;
        GM_ADDR localSlotAddr = localWinBase + slotOffset;
        uint64_t dataBytes = static_cast<uint64_t>(readItems) * sizeof(int32_t);
        LocalCopySlice(recvLocalEntryOutGM_ + static_cast<uint64_t>(rdispl + totalReceived) * sizeof(int32_t),
                       localSlotAddr, dataBytes);
        uint32_t readSlots = (readItems + maxIndicesPerSlot_ - 1U) / maxIndicesPerSlot_;
        localReadCnt += readSlots;
        totalReceived += readItems;
        WriteLocalCounter(localWinBase, indicesReadOffset_, srcRank, 0U, false, static_cast<int32_t>(localReadCnt));
    }
}

__aicore__ inline void EngramFetchTrainArch35::RecvIndicesFromPeers()
{
    if (!isReceiver_) {
        return;
    }
    GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
    uint32_t recvIdx = aivId_ - numSendCores_;
    LoadRecvCountsToUb();
    LocalTensor<int32_t> recvCountsUb = rankCountsBuf_.Get<int32_t>();
    LoadInt64ArrayToUb(rdisplsGM_);
    LocalTensor<int64_t> rdisplsUb = tempBuf_.Get<int64_t>();
    for (uint32_t srcRank = recvIdx; srcRank < numRanks_; srcRank += numRecvCores_) {
        if (srcRank == rankId_) {
            continue;
        }
        int32_t recvCount = recvCountsUb.GetValue(srcRank);
        int64_t rdispl = rdisplsUb.GetValue(srcRank);
        if (recvCount <= 0) {
            continue;
        }
        RecvIndicesFromPeer(localWinBase, srcRank, recvCount, rdispl);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        LocalTensor<int32_t> flagLocal = statusBuf_.Get<int32_t>();
        flagLocal.SetValue(0, 1);
        EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
        GM_ADDR flagAddr = indicesReadyFlagGM_ + static_cast<uint64_t>(srcRank) * sizeof(int32_t);
        GlobalTensor<int32_t> flagGM;
        flagGM.SetGlobalBuffer((__gm__ int32_t*)flagAddr);
        DataCopyParams flagParams = {1U, static_cast<uint16_t>(sizeof(int32_t)), 0U, 0U};
        DataCopyPad(flagGM, flagLocal, flagParams);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::ExchangeTokenWithLocalRead()
{
    if (isSender_) {
        LocalReadTableAndSend<HasSf>();
    }
    if (isReceiver_) {
        RecvTokensFromPeers<HasSf>();
    }
    SyncAll<true>();
}

template <bool HasSf>
__aicore__ inline uint32_t EngramFetchTrainArch35::RecvTokenChunk(GM_ADDR localWinBase, uint32_t srcRank,
                                                                  uint32_t subIdx, uint32_t myCount, int64_t sdispl,
                                                                  int64_t myStart, uint32_t totalReceived)
{
    uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
    uint64_t subIdxAreaBase = tokenDataOffset_ + srcRank * totalSlots_ * tokenSlotSize_ + subIdx * tokenSlotSize_;
    GM_ADDR localSubIdxBase = localWinBase + subIdxAreaBase;
    while (totalReceived < myCount) {
        int32_t remoteWriteCnt = ReadLocalCounter(localWinBase, tokenWriteOffset_, srcRank, subIdx);
        while (remoteWriteCnt <= 0 || static_cast<uint32_t>(remoteWriteCnt) <= totalReceived) {
            remoteWriteCnt = ReadLocalCounter(localWinBase, tokenWriteOffset_, srcRank, subIdx);
            TimeoutCheck(startTime, RECV_TOKEN_CHUNK_TIME_CHECK);
        }
        uint32_t available = static_cast<uint32_t>(remoteWriteCnt) - totalReceived;
        uint32_t remaining = myCount - totalReceived;
        uint32_t readItems = (available < remaining) ? available : remaining;
        uint32_t spaceToEnd = maxTokensPerSlot_ - (totalReceived % maxTokensPerSlot_);
        if (readItems > spaceToEnd) {
            readItems = spaceToEnd;
        }
        ascendc_assert(readItems != 0U, "RecvTokens readItems is 0");
        GM_ADDR localSlotAddr = localSubIdxBase + static_cast<uint64_t>(totalReceived % maxTokensPerSlot_) * rowStride_;
        GM_ADDR localSfSlotAddr = localSlotAddr + static_cast<uint64_t>(hiddenBytes_);
        ScatterSlotToOutput<HasSf>(localSlotAddr, localSfSlotAddr,
                                   static_cast<uint32_t>(sdispl) + myStart + totalReceived, readItems);
        totalReceived += readItems;
        WriteLocalCounter(localWinBase, tokenReadOffset_, srcRank, subIdx, true, static_cast<int32_t>(totalReceived));
    }
    return totalReceived;
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::RecvTokensFromPeers()
{
    if (!isReceiver_) {
        return;
    }

    GM_ADDR localWinBase = (GM_ADDR)ctxPtr_->commBuffer[rankId_];
    uint32_t recvIdx = aivId_ - numSendCores_;
    uint32_t subIdx = recvIdx / numRanks_;
    if (subIdx >= groupSize_) {
        return;
    }

    LoadDedupCountsToUb(reqSendCountsGM_);
    LoadInt64ArrayToUb(reqDedupSdisplsGM_);
    LocalTensor<int32_t> sendCountsUb = rankCountsBuf_.Get<int32_t>();
    LocalTensor<int64_t> sdisplsUb = tempBuf_.Get<int64_t>();

    for (uint32_t srcRank = recvIdx % numRanks_; srcRank < numRanks_; srcRank += numRecvCores_) {
        if (srcRank == rankId_) {
            continue;
        }
        int32_t recvCount = sendCountsUb.GetValue(srcRank);
        int64_t sdispl = sdisplsUb.GetValue(srcRank);
        if (recvCount <= 0) {
            continue;
        }
        uint32_t myStart;
        uint32_t myCount = CalcMyShareCount(subIdx, static_cast<uint32_t>(recvCount), myStart);
        if (myCount == 0U) {
            continue;
        }
        RecvTokenChunk<HasSf>(localWinBase, srcRank, subIdx, myCount, sdispl, static_cast<int64_t>(myStart), 0U);
    }
}

__aicore__ inline void EngramFetchTrainArch35::ScatterRowsPerToken(GM_ADDR srcBase, GM_ADDR dstBase, uint32_t rowBytes,
                                                                   uint32_t srcStride, uint32_t batchLen,
                                                                   const LocalTensor<uint32_t>& tokenIdxUb)
{
    for (uint32_t j = 0; j < batchLen; j++) {
        uint32_t originalIdx = tokenIdxUb.GetValue(j);
        if (originalIdx >= numTokens_) {
            continue;
        }
        GM_ADDR src = srcBase + static_cast<uint64_t>(j) * static_cast<uint64_t>(srcStride);
        GM_ADDR dst = dstBase + static_cast<uint64_t>(originalIdx) * static_cast<uint64_t>(rowBytes);
        LocalCopySlice(dst, src, static_cast<uint64_t>(rowBytes));
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::ScatterRowsBatched(GM_ADDR dataSrc, GM_ADDR dataDst, GM_ADDR sfSrc,
                                                                  GM_ADDR sfDst, uint32_t dataRowBytes,
                                                                  uint32_t sfRowBytes, uint32_t srcStride,
                                                                  uint32_t batchLen,
                                                                  const LocalTensor<uint32_t>& tokenIdxUb)
{
    uint32_t dataTileStride = Ceil(dataRowBytes, UB_ALIGN) * UB_ALIGN;
    uint32_t sfTileStride = Ceil(sfRowBytes, UB_ALIGN) * UB_ALIGN;
    uint32_t rowTileBytes = dataTileStride + (HasSf ? sfTileStride : 0U);
    uint32_t rowsPerTile = (rowTileBytes == 0U) ? 0U : (tileBytes_ / rowTileBytes);
    // GM→UB载入: 窗口行距32B对齐时tile与窗口行同构(data/sf交织无pad), 整块1条任务; 否则逐行排队(不等同步)
    bool bulkLoad = (srcStride == rowTileBytes) && (srcStride % UB_ALIGN == 0U);
    uint32_t j = 0;
    while (j < batchLen) {
        uint32_t tileRows = batchLen - j;
        if (tileRows > rowsPerTile) {
            tileRows = rowsPerTile;
        }
        LocalTensor<uint8_t> batchBuf = relayQue_.AllocTensor<uint8_t>();
        LoadScatterTile<HasSf>(batchBuf, dataSrc, sfSrc, j, tileRows, srcStride, dataRowBytes, sfRowBytes,
                               dataTileStride, rowTileBytes, bulkLoad);
        relayQue_.EnQue<uint8_t>(batchBuf);
        batchBuf = relayQue_.DeQue<uint8_t>();
        StoreScatterTile<HasSf>(batchBuf, dataDst, sfDst, tokenIdxUb, j, tileRows, dataRowBytes, sfRowBytes,
                                dataTileStride, rowTileBytes);
        relayQue_.FreeTensor<uint8_t>(batchBuf);
        j += tileRows;
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LoadScatterTile(LocalTensor<uint8_t> batchBuf, GM_ADDR dataSrc,
                                                               GM_ADDR sfSrc, uint32_t j, uint32_t tileRows,
                                                               uint32_t srcStride, uint32_t dataRowBytes,
                                                               uint32_t sfRowBytes, uint32_t dataTileStride,
                                                               uint32_t rowTileBytes, bool bulkLoad)
{
    if (bulkLoad) {
        GM_ADDR src = dataSrc + static_cast<uint64_t>(j) * srcStride;
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
        DataCopyExtParams mte2Params{1U, tileRows * srcStride, 0U, 0U, 0U};
        DataCopyPadExtParams<uint8_t> mte2Pad{false, 0, 0, 0};
        DataCopyPad(batchBuf, srcGm, mte2Params, mte2Pad);
    } else {
        for (uint32_t i = 0U; i < tileRows; i++) {
            GM_ADDR src = dataSrc + static_cast<uint64_t>(j + i) * srcStride;
            GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
            DataCopyExtParams loadParams{1U, dataRowBytes, 0U, 0U, 0U};
            DataCopyPadExtParams<uint8_t> loadPad{false, 0, 0, 0};
            DataCopyPad(batchBuf[i * rowTileBytes], srcGm, loadParams, loadPad);
            if constexpr (HasSf) {
                GM_ADDR sfRowSrc = sfSrc + static_cast<uint64_t>(j + i) * srcStride;
                GlobalTensor<uint8_t> sfSrcGm;
                sfSrcGm.SetGlobalBuffer((__gm__ uint8_t*)sfRowSrc);
                DataCopyExtParams sfParams{1U, sfRowBytes, 0U, 0U, 0U};
                DataCopyPadExtParams<uint8_t> sfPad{false, 0, 0, 0};
                DataCopyPad(batchBuf[i * rowTileBytes + dataTileStride], sfSrcGm, sfParams, sfPad);
            }
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::StoreScatterTile(LocalTensor<uint8_t> batchBuf, GM_ADDR dataDst,
                                                                GM_ADDR sfDst, const LocalTensor<uint32_t>& tokenIdxUb,
                                                                uint32_t j, uint32_t tileRows, uint32_t dataRowBytes,
                                                                uint32_t sfRowBytes, uint32_t dataTileStride,
                                                                uint32_t rowTileBytes)
{
    for (uint32_t k = 0; k < tileRows; k++) {
        uint32_t originalIdx = tokenIdxUb.GetValue(j + k);
        if (originalIdx >= numTokens_) {
            continue;
        }
        uint32_t rowOff = k * rowTileBytes;
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer((__gm__ uint8_t*)(dataDst + static_cast<uint64_t>(originalIdx) * dataRowBytes));
        DataCopyParams mte3Params{1U, static_cast<uint16_t>(dataRowBytes), 0U, 0U};
        DataCopyPad(dstGm, batchBuf[rowOff], mte3Params);
        if constexpr (HasSf) {
            GlobalTensor<uint8_t> sfDstGm;
            sfDstGm.SetGlobalBuffer((__gm__ uint8_t*)(sfDst + static_cast<uint64_t>(originalIdx) * sfRowBytes));
            DataCopyParams sfOutParams{1U, static_cast<uint16_t>(sfRowBytes), 0U, 0U};
            DataCopyPad(sfDstGm, batchBuf[rowOff + dataTileStride], sfOutParams);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::ScatterSlotToOutput(GM_ADDR srcBase, GM_ADDR sfSrcBase,
                                                                   uint32_t gatherBase, uint32_t rowCount)
{
    LocalTensor<uint32_t> tokenIdxUb = tokenIdxInRankBuf_.Get<uint32_t>();
    uint32_t tokenIdxBufCap = indicesBatchSize_;
    uint32_t hiddenBytesU32 = static_cast<uint32_t>(hiddenBytes_);
    uint32_t sfBytesU32 = static_cast<uint32_t>(sfBytes_);
    uint32_t srcStrideU32 = static_cast<uint32_t>(rowStride_);
    uint32_t dataTileStride = Ceil(hiddenBytesU32, UB_ALIGN) * UB_ALIGN;
    uint32_t sfTileStride = Ceil(sfBytesU32, UB_ALIGN) * UB_ALIGN;
    uint32_t rowTileBytes = dataTileStride + (HasSf ? sfTileStride : 0U);

    GlobalTensor<uint32_t> tokenIdxBatchGM;
    tokenIdxBatchGM.SetGlobalBuffer((__gm__ uint32_t*)reqRepsGM_);
    uint32_t done = 0;
    while (done < rowCount) {
        uint32_t batchLen = rowCount - done;
        if (batchLen > tokenIdxBufCap) {
            batchLen = tokenIdxBufCap;
        }
        DataCopyExtParams cpParams{1U, batchLen * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint32_t> cpPad{false, 0, 0, 0};
        DataCopyPad(tokenIdxUb, tokenIdxBatchGM[gatherBase + done], cpParams, cpPad);
        EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

        GM_ADDR batchSrc = srcBase + static_cast<uint64_t>(done) * rowStride_;
        GM_ADDR batchSfSrc = sfSrcBase + static_cast<uint64_t>(done) * rowStride_;
        if (rowTileBytes == 0U || rowTileBytes > tileBytes_) {
            // 单token行超tile容量(超大hidden/sf): 逐token兜底
            ScatterRowsPerToken(batchSrc, fetchedGM_, hiddenBytesU32, srcStrideU32, batchLen, tokenIdxUb);
            if constexpr (HasSf) {
                ScatterRowsPerToken(batchSfSrc, fetchedSfGM_, sfBytesU32, srcStrideU32, batchLen, tokenIdxUb);
            }
        } else {
            // 合批搬运: 同批搬运本批token的data行+sf行, 窗口行距32B对齐时整块载入
            ScatterRowsBatched<HasSf>(batchSrc, fetchedGM_, batchSfSrc, fetchedSfGM_, hiddenBytesU32, sfBytesU32,
                                      srcStrideU32, batchLen, tokenIdxUb);
        }
        done += batchLen;
    }
}

__aicore__ inline void EngramFetchTrainArch35::EnsureCachedTotalRecv()
{
    if (cachedTotalRecv_ >= 0) {
        return;
    }
    GM_ADDR lastRDisplSlot = rdisplsGM_ + (numRanks_ - 1) * sizeof(int64_t);
    GlobalTensor<int64_t> lastRDisplSlotGM;
    lastRDisplSlotGM.SetGlobalBuffer((__gm__ int64_t*)lastRDisplSlot);
    DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(lastRDisplSlotGM);
    GM_ADDR lastRecvSlot = recvCountsOutGM_ + (numRanks_ - 1) * sizeof(int32_t);
    GlobalTensor<int32_t> lastRecvSlotGM;
    lastRecvSlotGM.SetGlobalBuffer((__gm__ int32_t*)lastRecvSlot);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(lastRecvSlotGM);
    cachedTotalRecv_ = lastRDisplSlotGM.GetValue(0) + lastRecvSlotGM.GetValue(0);
}

__aicore__ inline uint32_t EngramFetchTrainArch35::CalcMyShareCount(uint32_t subIdx, uint32_t totalU32,
                                                                    uint32_t& myStart)
{
    uint32_t myShare = (totalU32 + groupSize_ - 1U) / groupSize_;
    myStart = subIdx * myShare;
    if (myStart >= totalU32) {
        return 0U;
    }
    uint32_t myEnd = myStart + myShare;
    if (subIdx == groupSize_ - 1U || myEnd > totalU32) {
        myEnd = totalU32;
    }
    return myEnd - myStart;
}

__aicore__ inline void EngramFetchTrainArch35::WriteNumRecv()
{
    EnsureCachedTotalRecv();
    LocalTensor<int32_t> tmp32 = indicesBuf_.Get<int32_t>();
    tmp32.SetValue(0, static_cast<int32_t>(cachedTotalRecv_));
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    DataCopyParams gmParamsScalar = {1U, static_cast<uint16_t>(sizeof(int32_t)), 0U, 0U};
    GlobalTensor<int32_t> numRecvOutGM;
    numRecvOutGM.SetGlobalBuffer((__gm__ int32_t*)numRecvOutGM_);
    DataCopyPad(numRecvOutGM, tmp32, gmParamsScalar);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

template <bool HasSf>
__aicore__ inline bool EngramFetchTrainArch35::GetLocalRowAddr(const LocalTensor<int32_t>& indicesUb,
                                                               const LocalTensor<uint32_t>& tokenIdxUb, int64_t j,
                                                               GM_ADDR& src, GM_ADDR& dst, GM_ADDR& sfSrc,
                                                               GM_ADDR& sfDst)
{
    int32_t globalIdx = indicesUb.GetValue(static_cast<uint32_t>(j));
    uint32_t localEntryIdx = static_cast<uint32_t>(
        static_cast<int64_t>(globalIdx) - static_cast<int64_t>(rankId_) * static_cast<int64_t>(numEntriesPerRank_));
    if (localEntryIdx >= static_cast<uint32_t>(numEntriesPerRank_)) {
        return false;
    }
    uint64_t tokenIdx = static_cast<uint64_t>(tokenIdxUb.GetValue(static_cast<uint32_t>(j)));
    src = (GM_ADDR)localStorageAddr_ + static_cast<uint64_t>(localEntryIdx) * static_cast<uint64_t>(hiddenBytes_);
    dst = fetchedGM_ + tokenIdx * static_cast<uint64_t>(hiddenBytes_);
    if constexpr (HasSf) {
        sfSrc = (GM_ADDR)sfTableGM_ + static_cast<uint64_t>(localEntryIdx) * sfBytes_;
        sfDst = fetchedSfGM_ + tokenIdx * sfBytes_;
    }
    return true;
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTablePerToken(int64_t batchLen)
{
    AscendC::WaitFlag<HardEvent::MTE2_S>(mte2SEvt_);
    uint32_t hiddenBytesU32 = static_cast<uint32_t>(hiddenBytes_);
    // 对齐无关: Pipe内改用DataCopyPad + 32B对齐tileStride, 非对齐hidden也走合批
    if (hiddenBytesU32 == 0U || hiddenBytesU32 > tileBytes_) {
        LocalReadTablePerTokenSlow<HasSf>(batchLen);
    } else {
        LocalReadTablePerTokenPipe<HasSf>(batchLen, hiddenBytesU32);
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTablePerTokenSlow(int64_t batchLen)
{
    LocalTensor<int32_t> indicesUb = indicesBuf_.Get<int32_t>();
    LocalTensor<uint32_t> tokenIdxUb = tokenIdxInRankBuf_.Get<uint32_t>();

    for (int64_t j = 0; j < batchLen; j++) {
        GM_ADDR src;
        GM_ADDR dst;
        GM_ADDR sfSrc;
        GM_ADDR sfDst;
        if (!GetLocalRowAddr<HasSf>(indicesUb, tokenIdxUb, j, src, dst, sfSrc, sfDst)) {
            continue;
        }
        LocalCopySlice(dst, src, static_cast<uint64_t>(hiddenBytes_));

        if constexpr (HasSf) {
            LocalCopySlice(sfDst, sfSrc, sfBytes_);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTablePerTokenPipe(int64_t batchLen, uint32_t hiddenBytesU32)
{
    LocalTensor<int32_t> indicesUb = indicesBuf_.Get<int32_t>();
    LocalTensor<uint32_t> tokenIdxUb = tokenIdxInRankBuf_.Get<uint32_t>();
    LocalTensor<uint64_t> dstAddrUb = positionsBuf_.Get<uint64_t>();
    uint32_t sfBytesU32 = static_cast<uint32_t>(sfBytes_);
    uint32_t sfUbStride = (sfBytesU32 + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    uint32_t dataTileStride = Ceil(hiddenBytesU32, UB_ALIGN) * UB_ALIGN;
    uint32_t rowsPerBuf = tileBytes_ / (dataTileStride + sfUbStride);
    uint32_t depth = (rowsPerBuf < ENGRAM_LOCAL_PIPE_DEPTH) ? rowsPerBuf : ENGRAM_LOCAL_PIPE_DEPTH;
    if (rowsPerBuf == 0U) {
        LocalReadTablePerTokenSlow<HasSf>(batchLen);
        return;
    }

    int64_t chunkStart = 0;
    while (chunkStart < batchLen) {
        LocalTensor<uint8_t> slotBase = relayQue_.AllocTensor<uint8_t>();

        int64_t jj = chunkStart;
        uint32_t n = LoadTokenPipeSlot<HasSf>(slotBase, indicesUb, tokenIdxUb, dstAddrUb, jj, batchLen, depth,
                                              dataTileStride, sfUbStride, sfBytesU32, hiddenBytesU32);
        relayQue_.EnQue<uint8_t>(slotBase);
        slotBase = relayQue_.DeQue<uint8_t>();

        StoreTokenPipeSlot<HasSf>(slotBase, dstAddrUb, n, depth, dataTileStride, sfUbStride, sfBytesU32,
                                  hiddenBytesU32);
        relayQue_.FreeTensor<uint8_t>(slotBase);

        chunkStart = jj;
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

template <bool HasSf>
__aicore__ inline uint32_t EngramFetchTrainArch35::LoadTokenPipeSlot(
    LocalTensor<uint8_t> slotBase, const LocalTensor<int32_t>& indicesUb, const LocalTensor<uint32_t>& tokenIdxUb,
    LocalTensor<uint64_t> dstAddrUb, int64_t& jj, int64_t batchLen, uint32_t depth, uint32_t dataTileStride,
    uint32_t sfUbStride, uint32_t sfBytesU32, uint32_t hiddenBytesU32)
{
    uint32_t n = 0;
    while (jj < batchLen && n < depth) {
        GM_ADDR src;
        GM_ADDR dst;
        GM_ADDR sfSrc;
        GM_ADDR sfDst;
        if (!GetLocalRowAddr<HasSf>(indicesUb, tokenIdxUb, jj, src, dst, sfSrc, sfDst)) {
            jj++;
            continue;
        }
        dstAddrUb.SetValue(n, reinterpret_cast<uint64_t>(dst));
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
        DataCopyExtParams dataInParams{1U, hiddenBytesU32, 0U, 0U, 0U};
        DataCopyPadExtParams<uint8_t> dataInPad{false, 0, 0, 0};
        DataCopyPad(slotBase[n * dataTileStride], srcGm, dataInParams, dataInPad);
        if constexpr (HasSf) {
            GlobalTensor<uint8_t> sfSrcGm;
            sfSrcGm.SetGlobalBuffer((__gm__ uint8_t*)sfSrc);
            DataCopyExtParams sfInParams{1U, sfBytesU32, 0U, 0U, 0U};
            DataCopyPadExtParams<uint8_t> sfInPad{false, 0, 0, 0};
            LocalTensor<uint8_t> sfInUb = slotBase.ReinterpretCast<uint8_t>();
            DataCopyPad(sfInUb[depth * dataTileStride + n * sfUbStride], sfSrcGm, sfInParams, sfInPad);
        }
        n++;
        jj++;
    }
    return n;
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::StoreTokenPipeSlot(LocalTensor<uint8_t> slotBase,
                                                                  LocalTensor<uint64_t> dstAddrUb, uint32_t n,
                                                                  uint32_t depth, uint32_t dataTileStride,
                                                                  uint32_t sfUbStride, uint32_t sfBytesU32,
                                                                  uint32_t hiddenBytesU32)
{
    for (uint32_t m = 0; m < n; m++) {
        uint64_t dstVal = dstAddrUb.GetValue(m);
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer((__gm__ uint8_t*)dstVal);
        DataCopyExtParams dataOutParams{1U, hiddenBytesU32, 0U, 0U, 0U};
        DataCopyPad(dstGm, slotBase[m * dataTileStride], dataOutParams);
        if constexpr (HasSf) {
            uint64_t tokenIdx = (dstVal - reinterpret_cast<uint64_t>(fetchedGM_)) / static_cast<uint64_t>(hiddenBytes_);
            GlobalTensor<uint8_t> sfDstGm;
            sfDstGm.SetGlobalBuffer((__gm__ uint8_t*)(fetchedSfGM_ + tokenIdx * sfBytes_));
            LocalTensor<uint8_t> sfOutUb = slotBase.ReinterpretCast<uint8_t>();
            DataCopyParams sfOutParams{1U, static_cast<uint16_t>(sfBytesU32), 0U, 0U};
            DataCopyPad(sfDstGm, sfOutUb[depth * dataTileStride + m * sfUbStride], sfOutParams);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTableAndSendLocal(uint32_t subIdx, int32_t sendCount,
                                                                          uint32_t indicesBufCap, int64_t srcDispl,
                                                                          int64_t dstDispl)
{
    if (sendCount <= 0) {
        return;
    }
    uint32_t myStart;
    uint32_t myCount = CalcMyShareCount(subIdx, static_cast<uint32_t>(sendCount), myStart);
    if (myCount == 0U) {
        return;
    }

    LocalTensor<int32_t> indicesUb = indicesBuf_.Get<int32_t>();
    LocalTensor<uint32_t> tokenIdxUb = tokenIdxInRankBuf_.Get<uint32_t>();
    GlobalTensor<int32_t> idxGM;
    idxGM.SetGlobalBuffer((__gm__ int32_t*)recvDedupListGM_);
    GlobalTensor<uint32_t> tokenIdxBatchGM;
    tokenIdxBatchGM.SetGlobalBuffer((__gm__ uint32_t*)reqRepsGM_);

    uint32_t totalSent = 0;
    while (totalSent < myCount) {
        uint32_t remaining = myCount - totalSent;
        uint32_t chunkLen = (remaining > maxTokensPerSlot_) ? maxTokensPerSlot_ : remaining;
        if (chunkLen > indicesBufCap) {
            chunkLen = indicesBufCap;
        }
        int64_t curIdx = srcDispl + static_cast<int64_t>(myStart) + totalSent;
        int64_t curDst = dstDispl + static_cast<int64_t>(myStart) + totalSent;
        IssueLocalReadChunk<HasSf>(chunkLen, curIdx, curDst, indicesUb, tokenIdxUb, idxGM, tokenIdxBatchGM);
        totalSent += chunkLen;
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::IssueLocalReadChunk(uint32_t chunkLen, int64_t curIdx, int64_t curDst,
                                                                   LocalTensor<int32_t> indicesUb,
                                                                   LocalTensor<uint32_t> tokenIdxUb,
                                                                   GlobalTensor<int32_t> indicesGM,
                                                                   GlobalTensor<uint32_t> tokenIdxBatchGM)
{
    DataCopyExtParams idxParams{1U, chunkLen * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> idxPad{false, 0, 0, 0};
    DataCopyPad(indicesUb, indicesGM[static_cast<uint32_t>(curIdx)], idxParams, idxPad);
    AscendC::SetFlag<HardEvent::MTE2_S>(mte2SEvt_);
    DataCopyExtParams permParams{1U, chunkLen * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<uint32_t> permPad{false, 0, 0, 0};
    DataCopyPad(tokenIdxUb, tokenIdxBatchGM[static_cast<uint32_t>(curDst)], permParams, permPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
    LocalReadTablePerToken<HasSf>(static_cast<int64_t>(chunkLen));
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline GM_ADDR EngramFetchTrainArch35::GetTableRowSrc(int32_t globalIdx, uint32_t numEntriesU32)
{
    GM_ADDR rowSrc = reinterpret_cast<GM_ADDR>(localStorageAddr_);
    if (globalIdx >= 0) {
        uint32_t localEntryIdx = static_cast<uint32_t>(globalIdx) - rankId_ * numEntriesU32;
        if (localEntryIdx < numEntriesU32) {
            rowSrc = reinterpret_cast<GM_ADDR>(localStorageAddr_) +
                     static_cast<uint64_t>(localEntryIdx) * static_cast<uint64_t>(hiddenBytes_);
        }
    }
    return rowSrc;
}

__aicore__ inline GM_ADDR EngramFetchTrainArch35::GetSfRowSrc(int32_t globalIdx, uint32_t numEntriesU32)
{
    GM_ADDR sfRowSrc = reinterpret_cast<GM_ADDR>(sfTableGM_);
    if (globalIdx >= 0) {
        uint32_t localEntryIdx = static_cast<uint32_t>(globalIdx) - rankId_ * numEntriesU32;
        if (localEntryIdx < numEntriesU32) {
            sfRowSrc = reinterpret_cast<GM_ADDR>(sfTableGM_) + static_cast<uint64_t>(localEntryIdx) * sfBytes_;
        }
    }
    return sfRowSrc;
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::GatherRowsToStaging(const LocalTensor<int32_t>& indicesUb,
                                                                   uint32_t chunkLen, uint32_t slotIdx)
{
    uint32_t hiddenBytesU32 = static_cast<uint32_t>(hiddenBytes_);
    uint32_t numEntriesU32 = static_cast<uint32_t>(numEntriesPerRank_);
    uint64_t hiddenBytesU64 = static_cast<uint64_t>(hiddenBytes_);
    uint32_t sfBytesU32 = static_cast<uint32_t>(sfBytes_);
    GM_ADDR stagingBase = stagingBase_ + static_cast<uint64_t>(slotIdx) * sendChunkRows_ * rowStride_;

    uint32_t dataTileStride = Ceil(hiddenBytesU32, UB_ALIGN) * UB_ALIGN;
    uint32_t sfTileStride = Ceil(sfBytesU32, UB_ALIGN) * UB_ALIGN;
    uint32_t rowTileBytes = dataTileStride + (HasSf ? sfTileStride : 0U);
    uint32_t rowsPerTile = (rowTileBytes == 0U) ? 0U : (tileBytes_ / rowTileBytes);
    if (hiddenBytesU32 == 0U || rowsPerTile == 0U) {
        GatherSlowRows<HasSf>(indicesUb, stagingBase, chunkLen, numEntriesU32, hiddenBytesU64);
        return;
    }

    uint32_t k = 0U;
    while (k < chunkLen) {
        uint32_t batchLen = chunkLen - k;
        if (batchLen > rowsPerTile) {
            batchLen = rowsPerTile;
        }
        LocalTensor<uint8_t> tileBuf = relayQue_.AllocTensor<uint8_t>();
        uint32_t sfBaseOff = batchLen * dataTileStride;
        LoadGatherTile<HasSf>(tileBuf, indicesUb, k, batchLen, numEntriesU32, hiddenBytesU32, sfBytesU32,
                              dataTileStride, sfTileStride, sfBaseOff);
        relayQue_.EnQue<uint8_t>(tileBuf);
        tileBuf = relayQue_.DeQue<uint8_t>();
        GM_ADDR batchStaging = stagingBase + static_cast<uint64_t>(k) * rowStride_;
        StoreGatherTile<HasSf>(tileBuf, batchStaging, batchLen, hiddenBytesU32, sfBytesU32, dataTileStride,
                               sfTileStride, sfBaseOff, hiddenBytesU64);
        relayQue_.FreeTensor<uint8_t>(tileBuf);
        k += batchLen;
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::GatherSlowRows(const LocalTensor<int32_t>& indicesUb,
                                                              GM_ADDR stagingBase, uint32_t chunkLen,
                                                              uint32_t numEntriesU32, uint64_t hiddenBytesU64)
{
    for (uint32_t k = 0U; k < chunkLen; k++) {
        GM_ADDR rowSrc = GetTableRowSrc(indicesUb.GetValue(k), numEntriesU32);
        LocalCopySlice(stagingBase + k * rowStride_, rowSrc, hiddenBytesU64);
        if constexpr (HasSf) {
            GM_ADDR sfRowSrc = GetSfRowSrc(indicesUb.GetValue(k), numEntriesU32);
            LocalCopySlice(stagingBase + k * rowStride_ + hiddenBytesU64, sfRowSrc, sfBytes_);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LoadGatherTile(LocalTensor<uint8_t> tileBuf,
                                                              const LocalTensor<int32_t>& indicesUb, uint32_t k,
                                                              uint32_t batchLen, uint32_t numEntriesU32,
                                                              uint32_t hiddenBytesU32, uint32_t sfBytesU32,
                                                              uint32_t dataTileStride, uint32_t sfTileStride,
                                                              uint32_t sfBaseOff)
{
    for (uint32_t i = 0U; i < batchLen; i++) {
        int32_t globalIdx = indicesUb.GetValue(k + i);
        uint32_t dataOff = i * dataTileStride;
        GM_ADDR rowSrc = GetTableRowSrc(globalIdx, numEntriesU32);
        GlobalTensor<uint8_t> srcGm;
        srcGm.SetGlobalBuffer((__gm__ uint8_t*)rowSrc);
        DataCopyExtParams dataParams{1U, hiddenBytesU32, 0U, 0U, 0U};
        DataCopyPadExtParams<uint8_t> dataPad{false, 0, 0, 0};
        DataCopyPad(tileBuf[dataOff], srcGm, dataParams, dataPad);
        if constexpr (HasSf) {
            GM_ADDR sfRowSrc = GetSfRowSrc(globalIdx, numEntriesU32);
            GlobalTensor<uint8_t> sfSrcGm;
            sfSrcGm.SetGlobalBuffer((__gm__ uint8_t*)sfRowSrc);
            DataCopyExtParams sfParams{1U, sfBytesU32, 0U, 0U, 0U};
            DataCopyPadExtParams<uint8_t> sfPad{false, 0, 0, 0};
            DataCopyPad(tileBuf[sfBaseOff + i * sfTileStride], sfSrcGm, sfParams, sfPad);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::StoreGatherTile(LocalTensor<uint8_t> tileBuf, GM_ADDR batchStaging,
                                                               uint32_t batchLen, uint32_t hiddenBytesU32,
                                                               uint32_t sfBytesU32, uint32_t dataTileStride,
                                                               uint32_t sfTileStride, uint32_t sfBaseOff,
                                                               uint64_t hiddenBytesU64)
{
    for (uint32_t i = 0U; i < batchLen; i++) {
        GM_ADDR rowDst = batchStaging + static_cast<uint64_t>(i) * rowStride_;
        GlobalTensor<uint8_t> dstGm;
        dstGm.SetGlobalBuffer((__gm__ uint8_t*)rowDst);
        DataCopyExtParams storeParams{1U, hiddenBytesU32, 0U, 0U, 0U};
        DataCopyPad(dstGm, tileBuf[i * dataTileStride], storeParams);
        if constexpr (HasSf) {
            GlobalTensor<uint8_t> sfDstGm;
            sfDstGm.SetGlobalBuffer((__gm__ uint8_t*)(rowDst + hiddenBytesU64));
            DataCopyExtParams sfStoreParams{1U, sfBytesU32, 0U, 0U, 0U};
            DataCopyPad(sfDstGm, tileBuf[sfBaseOff + i * sfTileStride], sfStoreParams);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTableAndSendRemote(uint32_t subIdx, uint32_t dstRank,
                                                                           int32_t sendCount, int64_t rdispl,
                                                                           uint32_t indicesBufCap, uint32_t dstIdx)
{
    if (sendCount <= 0) {
        return;
    }
    uint32_t myStart;
    uint32_t myCount = CalcMyShareCount(subIdx, static_cast<uint32_t>(sendCount), myStart);
    if (myCount == 0U) {
        return;
    }
    uint64_t handle = GetCommHandle(dstRank);
    GM_ADDR remoteCounterAddr =
        GetRemoteWinAddr(dstRank, tokenWriteOffset_) + rankId_ * STATE_OFFSET * groupSize_ + subIdx * STATE_OFFSET;
    GM_ADDR remoteSubIdxBase =
        GetRemoteWinAddr(dstRank, tokenDataOffset_) + rankId_ * totalSlots_ * tokenSlotSize_ + subIdx * tokenSlotSize_;
    LocalTensor<int32_t> indicesUb = indicesBuf_.Get<int32_t>();
    GlobalTensor<int32_t> recvGM;
    recvGM.SetGlobalBuffer((__gm__ int32_t*)recvDedupListGM_);

    uint32_t totalSent = 0;
    int32_t remoteReadCnt = 0;
    while (totalSent < myCount) {
        // A lane that never wraps cannot overwrite an unread row. Avoid a speculative
        // remote credit read (and its retirement) when the entire reply fits.
        if (myCount > maxTokensPerSlot_) {
            WaitRemoteCreditSlot(dstRank, subIdx, totalSent, indicesBufCap, remoteReadCnt);
        }

        uint32_t remaining = myCount - totalSent;
        uint32_t chunkLen = (remaining > indicesBufCap) ? indicesBufCap : remaining;
        uint32_t winPos = totalSent % maxTokensPerSlot_;
        uint32_t spaceToEnd = maxTokensPerSlot_ - winPos;
        if (chunkLen > spaceToEnd) {
            chunkLen = spaceToEnd;
        }
        if (chunkLen > sendChunkRows_) {
            chunkLen = sendChunkRows_;
        }
        uint32_t slotTail = sendChunkRows_ - (winPos % sendChunkRows_);
        if (chunkLen > slotTail) {
            chunkLen = slotTail;
        }
        ascendc_assert(chunkLen != 0U, "LocalReadTableAndSend chunkLen is 0");
        int64_t cur = static_cast<int64_t>(rdispl + myStart + totalSent);
        uint32_t slotIdx = dstIdx * stagingRingSlots_ + winPos / sendChunkRows_;
        SendRemoteChunk<HasSf>(handle, remoteCounterAddr, remoteSubIdxBase, dstRank, totalSent, chunkLen, cur,
                               indicesUb, recvGM, slotIdx, chunkLen == remaining);
        totalSent += chunkLen;
    }
    sharedJetty_.Submit();
    RetireCreditCounter();
}

__aicore__ inline void EngramFetchTrainArch35::WaitRemoteCreditSlot(uint32_t dstRank, uint32_t subIdx,
                                                                    uint32_t totalSent, uint32_t indicesBufCap,
                                                                    int32_t& remoteReadCnt)
{
    if (totalBlocks_ > 1U) {
        uint64_t startTime = static_cast<uint64_t>(AscendC::GetSystemCycle()) / ENGRAM_CYCLES_PER_US;
        if (!creditReadInFlight_ &&
            totalSent + indicesBufCap >= static_cast<uint32_t>(remoteReadCnt) + maxTokensPerSlot_) {
            PrefetchCreditCounter(dstRank, tokenReadOffset_, subIdx, true);
        }
        while (totalSent >= static_cast<uint32_t>(remoteReadCnt) + maxTokensPerSlot_) {
            PrefetchCreditCounter(dstRank, tokenReadOffset_, subIdx, true);
            remoteReadCnt = CompleteCreditCounter(startTime, LOCAL_READ_TABLE_SEND_REMOTE_TIME_CHECK);
            TimeoutCheck(startTime, LOCAL_READ_TABLE_SEND_REMOTE_TIME_CHECK);
        }
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::SendRemoteChunk(uint64_t handle, GM_ADDR remoteCounterAddr,
                                                               GM_ADDR remoteSubIdxBase, uint32_t dstRank,
                                                               uint32_t totalSent, uint32_t chunkLen, int64_t cur,
                                                               LocalTensor<int32_t> indicesUb,
                                                               GlobalTensor<int32_t> recvGM, uint32_t slotIdx,
                                                               bool isLast)
{
    DataCopyExtParams idxParams{1U, chunkLen * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> idxPad{false, 0, 0, 0};
    DataCopyPad(indicesUb, recvGM[static_cast<uint32_t>(cur)], idxParams, idxPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    GatherRowsToStaging<HasSf>(indicesUb, chunkLen, slotIdx);

    GM_ADDR stagingSrc = stagingBase_ + static_cast<uint64_t>(slotIdx) * sendChunkRows_ * rowStride_;
    GM_ADDR rowDst = remoteSubIdxBase + static_cast<uint64_t>(totalSent % maxTokensPerSlot_) * rowStride_;
    uint64_t sendBytes = static_cast<uint64_t>(chunkLen) * rowStride_;
    const uint64_t notify = static_cast<uint64_t>(totalSent) + chunkLen;
    int32_t ret = useSharedJetty_ ? sharedJetty_.WriteForwardData<true>(dstRank, rowDst, stagingSrc, sendBytes,
                                                                        remoteCounterAddr, notify, isLast) :
                                    hcomm_.WriteWithNotifyNbi<true, PIPE_S, PIPE_MTE3, URMA_NO_CQE_FENCE_CFG>(
                                        handle, rowDst, stagingSrc, sendBytes, remoteCounterAddr, notify);
    ENGRAM_COMM_CHECK(ret == 0, "WriteWithNotifyNbi failed, ret=%d, tag=ExToken_data, rankId=%u, dstRank=%u\n", ret,
                      rankId_, dstRank);
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::LocalReadTableAndSend()
{
    if (!isSender_ || numEntriesPerRank_ == 0) {
        return;
    }
    EnsureCachedTotalRecv();
    uint32_t subIdx = aivId_ / numRanks_;
    LoadDedupCountsToUb(recvDedupCountsGM_);
    LoadInt64ArrayToUb(recvDedupDisplsGM_);
    LocalTensor<int32_t> recvCountsUb = rankCountsBuf_.Get<int32_t>();
    LocalTensor<int64_t> rdisplsUb = tempBuf_.Get<int64_t>();
    if (subIdx >= groupSize_) {
        return;
    }
    const uint32_t indicesBufCap = sendChunkRows_;
    uint32_t dstIdx = 0U;
    const int64_t selfSrcDispl = rdisplsUb.GetValue(rankId_);
    for (uint32_t dstRank = aivId_ % numRanks_; dstRank < numRanks_; dstRank += numSendCores_) {
        int32_t sendCount = recvCountsUb.GetValue(dstRank);
        int64_t rdispl = rdisplsUb.GetValue(dstRank);
        if (dstRank == rankId_) {
            LocalReadTableAndSendLocal<HasSf>(subIdx, sendCount, indicesBatchSize_, selfSrcDispl, selfDstDispl_);
        } else {
            LocalReadTableAndSendRemote<HasSf>(subIdx, dstRank, sendCount, rdispl, indicesBufCap, dstIdx);
        }
        dstIdx++;
    }
}

__aicore__ inline void EngramFetchTrainArch35::LocalCopySlice(GM_ADDR dst, GM_ADDR src, uint64_t len)
{
    GlobalTensor<uint8_t> srcGm;
    GlobalTensor<uint8_t> dstGm;
    srcGm.SetGlobalBuffer((__gm__ uint8_t*)src);
    dstGm.SetGlobalBuffer((__gm__ uint8_t*)dst);

    uint64_t off = 0;
    while (off < len) {
        uint64_t thisLen = (len - off > tileBytes_) ? tileBytes_ : (len - off);
        LocalTensor<uint8_t> tmp = relayQue_.AllocTensor<uint8_t>();
        DataCopyExtParams mte2Params{1U, static_cast<uint32_t>(thisLen), 0U, 0U, 0U};
        DataCopyPadExtParams<uint8_t> mte2Pad{false, 0, 0, 0};
        DataCopyPad(tmp, srcGm[off], mte2Params, mte2Pad);
        relayQue_.EnQue<uint8_t>(tmp);
        tmp = relayQue_.DeQue<uint8_t>();
        DataCopyParams mte3Params{1U, static_cast<uint16_t>(thisLen), 0U, 0U};
        DataCopyPad(dstGm[off], tmp, mte3Params);
        relayQue_.FreeTensor<uint8_t>(tmp);
        off += thisLen;
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::SortInputIndices()
{
    tpipe_->ReleaseEventID<HardEvent::MTE2_S>(mte2SEvt_);
    tpipe_->ReleaseEventID<HardEvent::MTE2_S>(mte2SCntEvt_);
    tpipe_->Reset();

    SortLib::SortParams p;
    p.numTileData = sortNumTileData_;
    p.tileCount = (numTokens_ + p.numTileData - 1U) / p.numTileData;
    p.activeCores = (p.tileCount < totalBlocks_) ? p.tileCount : totalBlocks_;
    p.tmpUbSize = sortTmpUbSize_;
    p.totalElements = static_cast<int64_t>(numTokens_);
    p.isSingleCore = 0;
    p.jobIndex = static_cast<uint32_t>(AscendC::GetBlockIdx()); // 全核模式: 物理核号即 job
    p.totalJobs = static_cast<uint32_t>(AscendC::GetBlockNum());
    SortLib::SortInvoke<int32_t, int32_t, uint32_t, false>(
        tpipe_, (__gm__ int32_t*)indicesGM_, (__gm__ int32_t*)sortedIndicesGM_, (__gm__ int32_t*)permOutGM_,
        (__gm__ char*)sortWorkspaceGm_, p);

    tpipe_->Reset();
    InitUbBuffers();
}

// Count both raw requests and unique requests from one sorted tile. Only
// owner transitions need a binary search; a tile usually belongs to one owner.
__aicore__ inline uint32_t EngramFetchTrainArch35::LowerBound(LocalTensor<int32_t> values, uint32_t lo, uint32_t hi,
                                                              int64_t target)
{
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2U;
        if (values.GetValue(mid) < target) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__aicore__ inline void EngramFetchTrainArch35::CountRequestTile(uint32_t pos, uint32_t n, uint32_t used)
{
    auto ids = rankIDsBuf_.Get<int32_t>();
    auto starts = gatherTmpBuf_.Get<int32_t>();
    auto raw = statusBuf_.Get<int32_t>();
    auto unique = rankCountsBuf_.Get<int32_t>();
    uint32_t first = 0U;
    uint32_t head = 0U;
    const int32_t last = ids.GetValue(n - 1U);
    while (first < n) {
        const int32_t key = ids.GetValue(first);
        const uint32_t owner = key < 0 ? 0U : static_cast<uint32_t>(key / numEntriesPerRank_);
        const uint32_t slot = owner < numRanks_ ? owner : 0U;
        const int64_t limit = (static_cast<int64_t>(owner) + 1) * numEntriesPerRank_;
        const uint32_t end = last < limit ? n : LowerBound(ids, first + 1U, n, limit);
        const uint32_t next = end == n ? used : LowerBound(starts, head, used, pos + end);
        raw.SetValue(slot, raw.GetValue(slot) + static_cast<int32_t>(end - first));
        unique.SetValue(slot, unique.GetValue(slot) + static_cast<int32_t>(next - head));
        first = end;
        head = next;
    }
}

__aicore__ inline uint32_t EngramFetchTrainArch35::SourceAt(uint32_t pos)
{
    auto offsets = tempBuf_.Get<int64_t>();
    uint32_t lo = 0U;
    uint32_t hi = numRanks_;
    // The last equal offset belongs to the non-empty source after any empty ones.
    while (lo + 1U < hi) {
        uint32_t mid = (lo + hi) / 2U;
        if (offsets.GetValue(mid) <= pos) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__aicore__ inline void EngramFetchTrainArch35::CountReceivedTile(uint32_t pos, uint32_t n, uint32_t used)
{
    auto starts = gatherTmpBuf_.Get<int32_t>();
    auto counts = rankCountsBuf_.Get<int32_t>();
    auto offsets = tempBuf_.Get<int64_t>();
    uint32_t head = 0U;
    for (uint32_t src = SourceAt(pos); head < used && src < numRanks_; ++src) {
        const int64_t end = src + 1U < numRanks_ ? offsets.GetValue(src + 1U) : pos + n;
        const uint32_t next = end >= pos + n ? used : LowerBound(starts, head, used, end);
        counts.SetValue(src, counts.GetValue(src) + static_cast<int32_t>(next - head));
        head = next;
    }
}

// Both sides use the same change mask. Load the predecessor from GM even at
// core/tile cuts. On the owner, the first row from each source is always a head.
template <bool Requester>
__aicore__ inline uint32_t EngramFetchTrainArch35::CompactTile(uint32_t pos, uint32_t n)
{
    auto ids = rankIDsBuf_.Get<int32_t>();
    auto prev = divisorBuf_.Get<int32_t>();
    auto delta = positionsBuf_.Get<int32_t>();
    auto mask = maskBuf_.Get<uint8_t>();
    auto starts = gatherTmpBuf_.Get<int32_t>();
    auto perm = indicesBuf_.Get<int32_t>();
    auto payload = tokenIdxInRankBuf_.Get<int32_t>();
    GlobalTensor<int32_t> input;
    input.SetGlobalBuffer((__gm__ int32_t*)(Requester ? sortedIndicesGM_ : recvLocalEntryOutGM_));
    DataCopyExtParams cp{1U, n * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(ids, input[pos], cp, pad);
    if (pos != 0U) {
        DataCopyPad(prev, input[pos - 1U], cp, pad);
    } else if (n > 1U) {
        DataCopyExtParams shifted{1U, (n - 1U) * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> leftPad{true, 1, 0, 0};
        DataCopyPad(prev, input[0], shifted, leftPad);
    }
    if constexpr (Requester) {
        GlobalTensor<int32_t> original;
        original.SetGlobalBuffer((__gm__ int32_t*)permOutGM_);
        DataCopyPad(perm, original[pos], cp, pad);
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE2_V>();
    const uint32_t lanes = Ceil(n, INDEX_LANES) * INDEX_LANES;
    // CompareScalar reads full vectors. Seed only the last partial vector before Sub writes valid lanes.
    if (lanes != n) {
        AscendC::Duplicate<int32_t>(delta[lanes - INDEX_LANES], 0, INDEX_LANES);
        PipeBarrier<PIPE_V>();
    }
    if (pos != 0U || n > 1U) {
        AscendC::Sub<int32_t>(delta, ids, prev, n);
    }
    EngramFetchTrainSyncFunc<HardEvent::V_S>();
    if (pos == 0U) {
        delta.SetValue(0, 1);
    }
    if constexpr (!Requester) {
        auto offsets = tempBuf_.Get<int64_t>();
        for (uint32_t src = SourceAt(pos); src < numRanks_; ++src) {
            const int64_t start = offsets.GetValue(src);
            if (start >= pos + n) {
                break;
            }
            if (start >= pos) {
                delta.SetValue(static_cast<uint32_t>(start - pos), 1);
            }
        }
    }
    EngramFetchTrainSyncFunc<HardEvent::S_V>();
    CompareScalar(mask, delta, int32_t(0), AscendC::CMPMODE::NE, lanes);
    PipeBarrier<PIPE_V>();
    CreateVecIndex(delta, static_cast<int32_t>(pos), n);
    PipeBarrier<PIPE_V>();
    uint64_t selected = 0;
    auto pattern = mask.ReinterpretCast<uint32_t>();
    GatherMask(starts, delta, pattern, true, n, {1, 1, 0, 0}, selected);
    if constexpr (Requester) {
        GatherMask(payload, perm, pattern, true, n, {1, 1, 0, 0}, selected);
    } else {
        GatherMask(payload, ids, pattern, true, n, {1, 1, 0, 0}, selected);
    }
    EngramFetchTrainSyncFunc<HardEvent::V_S>();
    return static_cast<uint32_t>(selected);
}

template <bool Requester, bool Emit>
__aicore__ inline void EngramFetchTrainArch35::ScanTiles(uint32_t lo, uint32_t hi, uint32_t base)
{
    // The intervening count exchange uses status/rankCounts/temp/partialCounts
    // only. Keep starts and payload in UB until this core knows its GM offset.
    const bool fits = hi - lo <= indicesBatchSize_;
    for (uint32_t pos = lo; pos < hi;) {
        const uint32_t n = hi - pos < indicesBatchSize_ ? hi - pos : indicesBatchSize_;
        if (!Emit || !fits) {
            cachedHeads_ = CompactTile<Requester>(pos, n);
        }
        if constexpr (!Emit) {
            if constexpr (Requester) {
                localHeads_ += cachedHeads_;
                CountRequestTile(pos, n, cachedHeads_);
            } else {
                CountReceivedTile(pos, n, cachedHeads_);
            }
        } else if (cachedHeads_ != 0U) {
            EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();
            DataCopyExtParams cp{1U, cachedHeads_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            GlobalTensor<int32_t> out;
            out.SetGlobalBuffer((__gm__ int32_t*)(Requester ? reqRepsGM_ : recvDedupListGM_));
            DataCopyPad(out[base], tokenIdxInRankBuf_.Get<int32_t>(), cp);
            if constexpr (Requester) {
                GlobalTensor<int32_t> starts;
                starts.SetGlobalBuffer((__gm__ int32_t*)reqStartsGM_);
                DataCopyPad(starts[base], gatherTmpBuf_.Get<int32_t>(), cp);
            }
            EngramFetchTrainSyncFunc<HardEvent::MTE3_V>();
            base += cachedHeads_;
        }
        EngramFetchTrainSyncFunc<HardEvent::V_MTE2>();
        EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
        pos += n;
    }
}

__aicore__ inline void EngramFetchTrainArch35::RequestDedupCount()
{
    localHeads_ = 0U;
    auto counts = rankCountsBuf_.Get<int32_t>();
    auto raw = statusBuf_.Get<int32_t>();
    Duplicate<int32_t>(raw, 0, numRanks_);
    Duplicate<int32_t>(counts, 0, numRanks_);
    EngramFetchTrainSyncFunc<HardEvent::V_S>();
    uint32_t perCore = (numTokens_ + totalBlocks_ - 1U) / totalBlocks_;
    uint32_t lo = aivId_ * perCore;
    uint32_t hi = lo + perCore;
    if (hi > numTokens_) {
        hi = numTokens_;
    }
    if (lo < hi) {
        ScanTiles<true, false>(lo, hi, 0U);
    }
    WritePartialCounts(raw);
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer(
        (__gm__ int32_t*)(reqPartialCountsGM_ + static_cast<uint64_t>(aivId_) * numRanks_ * sizeof(int32_t)));
    DataCopyParams cntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
    DataCopyPad(partialGM, counts, cntParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::RequestDedupAggregateAndEmit()
{
    EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
    auto partialUb = partialCountsBuf_.Get<int32_t>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer((__gm__ int32_t*)reqPartialCountsGM_);
    uint32_t totalInts = totalBlocks_ * numRanks_;
    DataCopyExtParams cpParams{1U, totalInts * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(partialUb, partialGM, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    uint32_t base = 0U;
    requestRows_ = 0U;
    LocalTensor<int32_t> reqCountsUb = statusBuf_.Get<int32_t>();
    LocalTensor<int64_t> displsUb = tempBuf_.Get<int64_t>();
    for (uint32_t r = 0; r < numRanks_; ++r) {
        int32_t sum = 0;
        for (uint32_t c = 0; c < aivId_; ++c) {
            sum += partialUb.GetValue(c * numRanks_ + r);
        }
        base += static_cast<uint32_t>(sum);
        for (uint32_t c = aivId_; c < totalBlocks_; ++c) {
            sum += partialUb.GetValue(c * numRanks_ + r);
        }
        // Every core computes the prefix. Keep our own displacement for the local reply.
        if (r == rankId_) {
            selfDstDispl_ = requestRows_;
        }
        if (aivId_ == 0U) {
            displsUb.SetValue(r, requestRows_);
            reqCountsUb.SetValue(r, sum);
        }
        requestRows_ += static_cast<uint32_t>(sum);
    }
    if (aivId_ == 0U) {
        EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
        GlobalTensor<int32_t> countsOut;
        countsOut.SetGlobalBuffer((__gm__ int32_t*)reqSendCountsGM_);
        DataCopyParams cntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
        DataCopyPad(countsOut, reqCountsUb, cntParams);
        GlobalTensor<int64_t> displsOut;
        displsOut.SetGlobalBuffer((__gm__ int64_t*)reqDedupSdisplsGM_);
        DataCopyParams displParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int64_t)), 0U, 0U};
        DataCopyPad(displsOut, displsUb, displParams);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        if (savedSendGM_ != nullptr) {
            // Expand backwards in statusBuf_ after its dense counts have been copied.
            constexpr uint32_t stride = UB_ALIGN / sizeof(int32_t);
            for (uint32_t i = numRanks_; i > 0U; --i) {
                reqCountsUb.SetValue((i - 1U) * stride, reqCountsUb.GetValue(i - 1U));
            }
            EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
            WriteSendCountSlots(savedSendGM_, reqCountsUb);
            EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        }
    }
    uint32_t perCore = (numTokens_ + totalBlocks_ - 1U) / totalBlocks_;
    uint32_t lo = aivId_ * perCore;
    uint32_t hi = lo + perCore;
    if (hi > numTokens_) {
        hi = numTokens_;
    }
    if (lo < hi) {
        headBase_ = base;
        ScanTiles<true, true>(lo, hi, base);
    }
}

// Owner-side scan over the legacy N-entry recv_local_entry segments. Segments
// follow source rank order and are already ascending, so adjacent duplicates
// are removed within each source while source boundaries always start a run.
__aicore__ inline void EngramFetchTrainArch35::OwnerDedupCount()
{
    EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
    auto recvCounts = statusBuf_.Get<int32_t>();
    GlobalTensor<int32_t> recvCountsGM;
    recvCountsGM.SetGlobalBuffer((__gm__ int32_t*)recvCountsOutGM_);
    DataCopyExtParams cntCp{1U, numRanks_ * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cntPad{false, 0, 0, 0};
    DataCopyPad(recvCounts, recvCountsGM, cntCp, cntPad);
    auto rdispls = tempBuf_.Get<int64_t>();
    GlobalTensor<int64_t> rdisplsGM;
    rdisplsGM.SetGlobalBuffer((__gm__ int64_t*)rdisplsGM_);
    DataCopyExtParams dispCp{1U, numRanks_ * static_cast<uint32_t>(sizeof(int64_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int64_t> dispPad{false, 0, 0, 0};
    DataCopyPad(rdispls, rdisplsGM, dispCp, dispPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    const int64_t rows = rdispls.GetValue(numRanks_ - 1U) + static_cast<int64_t>(recvCounts.GetValue(numRanks_ - 1U));
    CheckEngramReceiveRows(rows, recvCapacity_);
    const uint32_t totalRecv = static_cast<uint32_t>(rows);
    auto counts = rankCountsBuf_.Get<int32_t>();
    Duplicate<int32_t>(counts, 0, numRanks_);
    EngramFetchTrainSyncFunc<HardEvent::V_S>();
    uint32_t perCore = (totalRecv + totalBlocks_ - 1U) / totalBlocks_;
    uint32_t lo = aivId_ * perCore;
    uint32_t hi = lo + perCore;
    if (hi > totalRecv) {
        hi = totalRecv;
    }
    if (lo < hi) {
        ScanTiles<false, false>(lo, hi, 0U);
    }
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer(
        (__gm__ int32_t*)(recvPartialCountsGM_ + static_cast<uint64_t>(aivId_) * numRanks_ * sizeof(int32_t)));
    DataCopyParams cntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
    DataCopyPad(partialGM, counts, cntParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::OwnerDedupAggregateAndEmit()
{
    EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
    auto partialUb = partialCountsBuf_.Get<int32_t>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer((__gm__ int32_t*)recvPartialCountsGM_);
    uint32_t totalInts = totalBlocks_ * numRanks_;
    DataCopyExtParams cpParams{1U, totalInts * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(partialUb, partialGM, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    uint32_t base = 0U;
    // Only core zero publishes per-source counts and offsets. Other cores
    // need just the number of heads emitted by their predecessors.
    for (uint32_t i = 0; i < aivId_ * numRanks_; ++i) {
        base += static_cast<uint32_t>(partialUb.GetValue(i));
    }
    if (aivId_ == 0U) {
        auto dedupCounts = rankCountsBuf_.Get<int32_t>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            int32_t sum = 0;
            for (uint32_t c = 0; c < totalBlocks_; ++c) {
                sum += partialUb.GetValue(c * numRanks_ + r);
            }
            dedupCounts.SetValue(r, sum);
        }
        auto displUb = partialUb.ReinterpretCast<int64_t>();
        int64_t accum = 0;
        for (uint32_t r = 0; r < numRanks_; ++r) {
            displUb.SetValue(r, accum);
            accum += dedupCounts.GetValue(r);
        }
        EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
        GlobalTensor<int32_t> countsOut;
        countsOut.SetGlobalBuffer((__gm__ int32_t*)recvDedupCountsGM_);
        DataCopyParams cntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
        DataCopyPad(countsOut, dedupCounts, cntParams);
        GlobalTensor<int64_t> displOut;
        displOut.SetGlobalBuffer((__gm__ int64_t*)recvDedupDisplsGM_);
        DataCopyParams displParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int64_t)), 0U, 0U};
        DataCopyPad(displOut, displUb, displParams);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        if (savedTotalsGM_ != nullptr) {
            partialUb.SetValue(0, static_cast<int32_t>(requestRows_));
            partialUb.SetValue(1, static_cast<int32_t>(accum));
            EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
            GlobalTensor<int32_t> totals;
            totals.SetGlobalBuffer((__gm__ int32_t*)savedTotalsGM_);
            DataCopyParams param = {1U, static_cast<uint16_t>(2U * sizeof(int32_t)), 0U, 0U};
            DataCopyPad(totals, partialUb, param);
            EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        }
    }
    auto recvCounts = statusBuf_.Get<int32_t>();
    auto rdispls = tempBuf_.Get<int64_t>();
    const int64_t rows = rdispls.GetValue(numRanks_ - 1U) + static_cast<int64_t>(recvCounts.GetValue(numRanks_ - 1U));
    CheckEngramReceiveRows(rows, recvCapacity_);
    const uint32_t totalRecv = static_cast<uint32_t>(rows);
    uint32_t perCore = (totalRecv + totalBlocks_ - 1U) / totalBlocks_;
    uint32_t lo = aivId_ * perCore;
    uint32_t hi = lo + perCore;
    if (hi > totalRecv) {
        hi = totalRecv;
    }
    if (lo < hi) {
        ScanTiles<false, true>(lo, hi, base);
    }
}

// Only combine verified consecutive positions in the permutation. The GM
// stride excludes the row itself and is expressed in bytes.
__aicore__ inline uint32_t EngramFetchTrainArch35::ExpansionBatch(LocalTensor<int32_t> positions, uint32_t limit,
                                                                  uint32_t dst, uint32_t bytes, uint32_t& gap)
{
    uint32_t prev = static_cast<uint32_t>(positions.GetValue(1));
    const uint32_t step = prev - dst;
    if (prev <= dst || prev >= numTokens_ || step - 1U > UINT32_MAX / bytes) {
        return 1U;
    }
    uint32_t count = 2U;
    for (; count < limit; ++count) {
        const uint32_t pos = static_cast<uint32_t>(positions.GetValue(count));
        if (pos >= numTokens_ || pos <= prev || pos - prev != step) {
            break;
        }
        prev = pos;
    }
    if (count < EXPAND_MIN_ROWS) {
        return 1U;
    }
    gap = (step - 1U) * bytes;
    return count;
}

// DataCopyPad consumes a block-aligned UB row but writes only the payload bytes to GM.
// Copy raw bits, including the padded final block for short SF rows.
__aicore__ inline void EngramFetchTrainArch35::ReplicateRow(LocalTensor<uint8_t> row, uint32_t paddedBytes,
                                                            uint32_t rows)
{
    const uint32_t width = paddedBytes / sizeof(float);
    const uint8_t repeatStride = static_cast<uint8_t>(paddedBytes / UB_ALIGN);
    auto values = row.ReinterpretCast<float>();
    EngramFetchTrainSyncFunc<HardEvent::MTE2_V>();
    for (uint32_t offset = 0; offset < width; offset += INDEX_LANES) {
        const uint32_t lanes = width - offset < INDEX_LANES ? width - offset : INDEX_LANES;
        AscendC::Copy(values[width + offset], values[offset], lanes, static_cast<uint8_t>(rows - 1U),
                      {1, 1, repeatStride, 0});
    }
    EngramFetchTrainSyncFunc<HardEvent::V_MTE3>();
}

// The normal self and remote paths have already filled one original position
// per run. A representative is read-only throughout this parallel expansion.
__aicore__ inline void EngramFetchTrainArch35::ExpandRun(uint32_t first, uint32_t last, uint32_t representative)
{
    // Expand the payload and its scale factors using the same original positions.
    for (uint64_t offset = 0; offset < static_cast<uint64_t>(hiddenBytes_); offset += tileBytes_) {
        const uint64_t left = hiddenBytes_ - offset;
        ExpandSlice(first, last, representative, fetchedGM_ + offset, hiddenBytes_,
                    static_cast<uint32_t>(left < tileBytes_ ? left : tileBytes_));
    }
    for (uint64_t offset = 0; offset < sfBytes_; offset += tileBytes_) {
        const uint64_t left = sfBytes_ - offset;
        ExpandSlice(first, last, representative, fetchedSfGM_ + offset, sfBytes_,
                    static_cast<uint32_t>(left < tileBytes_ ? left : tileBytes_));
    }
}

__aicore__ inline void EngramFetchTrainArch35::ExpandSlice(uint32_t first, uint32_t last, uint32_t representative,
                                                           GM_ADDR output, uint64_t stride, uint32_t bytes)
{
    GlobalTensor<int32_t> perm;
    perm.SetGlobalBuffer((__gm__ int32_t*)permOutGM_);
    GlobalTensor<uint8_t> data;
    data.SetGlobalBuffer(output);
    auto positions = tokenIdxInRankBuf_.Get<int32_t>();
    auto row = relayQue_.AllocTensor<uint8_t>();
    DataCopyExtParams rowCp{1U, bytes, 0U, 0U, 0U};
    DataCopyPadExtParams<uint8_t> rowPad{false, 0, 0, 0};
    DataCopyPad(row, data[static_cast<uint64_t>(representative) * stride], rowCp, rowPad);
    relayQue_.EnQue<uint8_t>(row);
    row = relayQue_.DeQue<uint8_t>();
    // Decide per run, including high-U inputs with a single long repeated ID.
    const uint32_t paddedBytes = Ceil(bytes, UB_ALIGN) * UB_ALIGN;
    const uint32_t capacity =
        (last - first >= EXPAND_MIN_ROWS && stride == bytes && paddedBytes != 0U) ? tileBytes_ / paddedBytes : 0U;
    const uint32_t batchRows = capacity < EXPAND_BATCH_ROWS ? capacity : EXPAND_BATCH_ROWS;
    const bool batch = batchRows >= EXPAND_MIN_ROWS && paddedBytes / UB_ALIGN <= UINT8_MAX;
    bool replicated = false;
    while (first < last) {
        uint32_t n = last - first < indicesBatchSize_ ? last - first : indicesBatchSize_;
        DataCopyExtParams cp{1U, n * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        const bool cached = cachedPermStart_ != UINT32_MAX;
        const uint32_t offset = cached ? first - cachedPermStart_ : 0U;
        if (!cached) {
            DataCopyPad(positions, perm[first], cp, pad);
            EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
        }
        for (uint32_t j = 0; j < n;) {
            if (batch && n - j >= EXPAND_MIN_ROWS) {
                const uint32_t dst = static_cast<uint32_t>(positions.GetValue(offset + j));
                uint32_t gap = 0U;
                const uint32_t limit = n - j < batchRows ? n - j : batchRows;
                const uint32_t count = ExpansionBatch(positions[offset + j], limit, dst, bytes, gap);
                if (count > 1U) {
                    if (!replicated) {
                        ReplicateRow(row, paddedBytes, batchRows);
                        replicated = true;
                    }
                    DataCopyExtParams out{static_cast<uint16_t>(count), bytes, 0U, gap, 0U};
                    DataCopyPad(data[static_cast<uint64_t>(dst) * stride], row, out);
                    j += count;
                    continue;
                }
            }
            // On irregular input retry only once per group of scalar stores.
            const uint32_t stop = (batch && ((n - j) > EXPAND_MIN_ROWS)) ? (j + EXPAND_MIN_ROWS) : n;
            for (; j < stop; ++j) {
                const uint32_t dst = static_cast<uint32_t>(positions.GetValue(offset + j));
                if (dst < numTokens_) {
                    DataCopyPad(data[static_cast<uint64_t>(dst) * stride], row, rowCp);
                }
            }
        }
        if (!cached) {
            EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
        }
        first += n;
    }
    relayQue_.FreeTensor<uint8_t>(row);
}

// Keep only runs with more than one row. The scalar expansion path still
// handles short batches and workloads dominated by long runs.
__aicore__ inline uint32_t EngramFetchTrainArch35::SelectRepeatedRuns(uint32_t n)
{
    auto begins = rankIDsBuf_.Get<int32_t>();
    auto ends = indicesBuf_.Get<int32_t>();
    auto lengths = divisorBuf_.Get<int32_t>();
    auto mask = maskBuf_.Get<uint8_t>();
    auto selected = gatherTmpBuf_.Get<int32_t>();
    const uint32_t lanes = Ceil(n, INDEX_LANES) * INDEX_LANES;
    EngramFetchTrainSyncFunc<HardEvent::S_V>();
    if (lanes != n) {
        // Padding represents singleton runs so the NE 1 comparison leaves their mask bits clear.
        AscendC::Duplicate<int32_t>(lengths[lanes - INDEX_LANES], 1, INDEX_LANES);
        PipeBarrier<PIPE_V>();
    }
    AscendC::Sub<int32_t>(lengths, ends, begins, n);
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, lengths, int32_t(1), AscendC::CMPMODE::NE, lanes);
    PipeBarrier<PIPE_V>();
    CreateVecIndex(lengths, int32_t(0), lanes);
    PipeBarrier<PIPE_V>();
    uint64_t count = 0U;
    GatherMask(selected, lengths, mask.ReinterpretCast<uint32_t>(), true, n, {1, 1, 0, 0}, count);
    EngramFetchTrainSyncFunc<HardEvent::V_S>();
    return static_cast<uint32_t>(count);
}

__aicore__ inline void EngramFetchTrainArch35::ExpandRequests()
{
    const uint32_t perCore = (numTokens_ + totalBlocks_ - 1U) / totalBlocks_;
    const uint32_t lo = aivId_ * perCore;
    if (lo >= numTokens_) {
        return;
    }
    const uint32_t hi = lo + perCore < numTokens_ ? lo + perCore : numTokens_;
    if (localHeads_ == hi - lo) {
        return; // Every local row is already a representative.
    }

    // Same row partition as RequestDedupCount. Only the immediately preceding
    // run can extend into this core, even when it spans many empty partitions.
    uint32_t run = headBase_ == 0U ? 0U : headBase_ - 1U;
    const uint32_t limit = headBase_ + localHeads_;
    GlobalTensor<int32_t> startsGM;
    GlobalTensor<int32_t> repsGM;
    startsGM.SetGlobalBuffer((__gm__ int32_t*)reqStartsGM_);
    repsGM.SetGlobalBuffer((__gm__ int32_t*)reqRepsGM_);
    auto begins = rankIDsBuf_.Get<int32_t>();
    auto ends = indicesBuf_.Get<int32_t>();
    auto reps = positionsBuf_.Get<int32_t>();
    auto selected = gatherTmpBuf_.Get<int32_t>();
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    // Reuse the same targets for all short runs, payload slices and scales.
    // The first batch's MTE2_S also waits for this copy.
    const bool sparse = requestRows_ > numTokens_ / 2U;
    cachedPermStart_ = UINT32_MAX;
    if (sparse && ((hi - lo) <= indicesBatchSize_) && ((hi - lo - localHeads_) > 1U)) {
        GlobalTensor<int32_t> perm;
        perm.SetGlobalBuffer((__gm__ int32_t*)permOutGM_);
        DataCopyExtParams cp{1U, (hi - lo) * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(tokenIdxInRankBuf_.Get<int32_t>(), perm[lo], cp, pad);
        cachedPermStart_ = lo;
    }
    uint32_t start = 0U;
    while (run < limit) {
        const uint32_t batch = limit - run < indicesBatchSize_ ? limit - run : indicesBatchSize_;
        const uint32_t validEnds = ((run + batch) == requestRows_) ? (batch - 1U) : batch;
        DataCopyExtParams cp{1U, batch * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(reps, repsGM[run], cp, pad);
        const bool filter = (batch >= INDEX_LANES) && sparse;
        if (filter) {
            DataCopyPad(begins, startsGM[run], cp, pad);
        }
        if (validEnds > 0U) {
            DataCopyExtParams endsCp{1U, validEnds * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPad(ends, startsGM[run + 1U], endsCp, pad);
        }
        EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();
        if (validEnds < batch) {
            ends.SetValue(validEnds, static_cast<int32_t>(numTokens_));
        }
        const uint32_t count = filter ? SelectRepeatedRuns(batch) : batch;
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t i = filter ? static_cast<uint32_t>(selected.GetValue(j)) : j;
            if (filter) {
                start = static_cast<uint32_t>(begins.GetValue(i));
            }
            const uint32_t end = static_cast<uint32_t>(ends.GetValue(i));
            const uint32_t first = start < lo ? lo : start + 1U;
            if (first < end && first < hi) {
                ExpandRun(first, end < hi ? end : hi, static_cast<uint32_t>(reps.GetValue(i)));
            }
            start = end;
        }
        if (filter) {
            // A short scalar tail needs the boundary even if this batch selected no runs.
            start = static_cast<uint32_t>(ends.GetValue(batch - 1U));
        }
        EngramFetchTrainSyncFunc<HardEvent::S_MTE2>();
        run += batch;
    }
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::WriteSendCountSlots(GM_ADDR dst, LocalTensor<int32_t> slots)
{
    GlobalTensor<int32_t> out;
    out.SetGlobalBuffer((__gm__ int32_t*)dst);
    DataCopyExtParams params{1U, numRanks_ * UB_ALIGN, 0U, 0U, 0U};
    DataCopyPad(out, slots, params);
}

__aicore__ inline void EngramFetchTrainArch35::WritePartialCounts(LocalTensor<int32_t> cntUb)
{
    EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer(
        (__gm__ int32_t*)(partialCountsGM_ + static_cast<uint64_t>(aivId_) * numRanks_ * sizeof(int32_t)));
    DataCopyParams cntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
    DataCopyPad(partialGM, cntUb, cntParams);
    EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void EngramFetchTrainArch35::ComputeSdisplsLocal()
{
    LocalTensor<int32_t> partialUb = partialCountsBuf_.Get<int32_t>();
    GlobalTensor<int32_t> partialGM;
    partialGM.SetGlobalBuffer((__gm__ int32_t*)partialCountsGM_);
    uint32_t totalInts = totalBlocks_ * numRanks_;
    DataCopyExtParams cpParams{1U, totalInts * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> cpPad{false, 0, 0, 0};
    DataCopyPad(partialUb, partialGM, cpParams, cpPad);
    EngramFetchTrainSyncFunc<HardEvent::MTE2_S>();

    LocalTensor<int32_t> countsLocal = rankCountsBuf_.Get<int32_t>();
    for (uint32_t r = 0; r < numRanks_; r++) {
        int32_t sum = 0;
        for (uint32_t c = 0; c < totalBlocks_; c++) {
            sum += partialUb.GetValue(c * numRanks_ + r);
        }
        countsLocal.SetValue(r, sum);
    }

    LocalTensor<int64_t> sdisplsUb = tempBuf_.Get<int64_t>();
    int64_t sdisplsAccum = 0;
    for (uint32_t r = 0; r < numRanks_; r++) {
        int32_t sCount = countsLocal.GetValue(r);
        sdisplsUb.SetValue(r, sdisplsAccum);
        sdisplsAccum += static_cast<int64_t>(sCount);
    }

    if (aivId_ == 0) {
        // Publish all 32-byte count slots in one transfer before the existing count barrier.
        static_assert(STATE_OFFSET == UB_ALIGN, "statusBuf_ must cover all padded send counts");
        constexpr uint32_t slotInts = UB_ALIGN / sizeof(int32_t);
        LocalTensor<int32_t> slots = statusBuf_.Get<int32_t>();
        Duplicate<int32_t>(slots, 0, numRanks_ * slotInts);
        EngramFetchTrainSyncFunc<HardEvent::V_S>();
        for (uint32_t r = 0; r < numRanks_; ++r) {
            slots.SetValue(r * slotInts, countsLocal.GetValue(r));
        }
        EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
        WriteSendCountSlots(sendCountsOutGM_, slots);
        GlobalTensor<int64_t> sdisplsOutGM;
        sdisplsOutGM.SetGlobalBuffer((__gm__ int64_t*)sdisplsGM_);
        DataCopyParams sdisplParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int64_t)), 0U, 0U};
        DataCopyPad(sdisplsOutGM, sdisplsUb, sdisplParams);
        EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
    }
}

__aicore__ inline void EngramFetchTrainArch35::CountAndSortPhase()
{
    if (numTokens_ == 0U) {
        // Empty ranks send no requests, but peers may still target entries on this rank's
        // table shard. Publish zero local counts and keep the same SyncAll sequence as
        // active ranks so they can serve those remote requests.
        LocalTensor<int32_t> countsLocal = rankCountsBuf_.Get<int32_t>();
        Duplicate<int32_t>(countsLocal, 0, numRanks_);
        EngramFetchTrainSyncFunc<HardEvent::V_S>();
        SyncAll<true>();
        // Match the count pass of active ranks.
        SyncAll<true>();
        if (aivId_ == 0U) {
            constexpr uint32_t slotInts = UB_ALIGN / sizeof(int32_t);
            static_assert(STATE_OFFSET == UB_ALIGN, "statusBuf_ must cover all padded send counts");
            LocalTensor<int32_t> slots = statusBuf_.Get<int32_t>();
            Duplicate<int32_t>(slots, 0, numRanks_ * slotInts);
            EngramFetchTrainSyncFunc<HardEvent::V_S>();
            EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
            WriteSendCountSlots(sendCountsOutGM_, slots);
            if (savedSendGM_ != nullptr) {
                WriteSendCountSlots(savedSendGM_, slots);
            }
            EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();

            LocalTensor<int64_t> sdisplsUb = tempBuf_.Get<int64_t>();
            for (uint32_t r = 0; r < numRanks_; ++r) {
                sdisplsUb.SetValue(r, static_cast<int64_t>(0));
            }
            EngramFetchTrainSyncFunc<HardEvent::S_MTE3>();
            GlobalTensor<int64_t> sdisplsOutGM;
            sdisplsOutGM.SetGlobalBuffer((__gm__ int64_t*)sdisplsGM_);
            DataCopyParams sdisplParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int64_t)), 0U, 0U};
            DataCopyPad(sdisplsOutGM, sdisplsUb, sdisplParams);
            GlobalTensor<int32_t> reqCountsOut;
            reqCountsOut.SetGlobalBuffer((__gm__ int32_t*)reqSendCountsGM_);
            DataCopyParams reqCntParams = {1U, static_cast<uint16_t>(numRanks_ * sizeof(int32_t)), 0U, 0U};
            DataCopyPad(reqCountsOut, slots, reqCntParams);
            GlobalTensor<int64_t> reqDisplsOut;
            reqDisplsOut.SetGlobalBuffer((__gm__ int64_t*)reqDedupSdisplsGM_);
            DataCopyPad(reqDisplsOut, sdisplsUb, sdisplParams);
            EngramFetchTrainSyncFunc<HardEvent::MTE3_S>();
        }
        // Match ComputeSdisplsLocal / RequestDedupAggregateAndEmit barriers.
        SyncAll<true>();
        return;
    }
    SortInputIndices();
    SyncAll<true>();
    RequestDedupCount();
    SyncAll<true>();
    ComputeSdisplsLocal();
    RequestDedupAggregateAndEmit();
    SyncAll<true>();
}

template <bool HasSf>
__aicore__ inline void EngramFetchTrainArch35::Process()
{
    if ASCEND_IS_AIV {
        if (numEntriesPerRank_ == 0) {
            return;
        }

        // 前向在通信阶段开始前检查一次初始化状态。批量入队失败没有明确的可重试错误码，按原路径立即报错。
        if (useSharedJetty_) {
            sharedJetty_.CheckInitialized();
        }
        InitFlagsAndCounters();
        CountAndSortPhase();
        SendCountPhase();
        ExchangeIndices();
        sharedJetty_.Drain();
        SyncAll<true>();
        OwnerDedupCount();
        SyncAll<true>();
        OwnerDedupAggregateAndEmit();
        SyncAll<true>();
        ExchangeTokenWithLocalRead<HasSf>();
        sharedJetty_.Drain();
        if (requestRows_ < numTokens_) {
            ExpandRequests();
        }
        if (aivId_ == 0) {
            WriteNumRecv();
        }
    }
}

#endif

} // namespace Mc2Kernel

#endif
