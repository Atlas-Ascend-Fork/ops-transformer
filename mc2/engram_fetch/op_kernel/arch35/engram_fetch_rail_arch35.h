/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file engram_fetch_rail_arch35.h
 * \brief engram_fetch_rail算子arch35 kernel实现
 */

#ifndef ENGRAM_FETCH_RAIL_ARCH35_H
#define ENGRAM_FETCH_RAIL_ARCH35_H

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
#include "../engram_fetch_tiling_data.h"
#include "../engram_fetch_utils.h"
#include "adv_api/hccl/hccl.h"
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif
#include "adv_api/index/arithprogression.h"

namespace Mc2Kernel {

#if defined(ENABLE_ENGRAM_FETCH_KERNEL)

// 小 batch 阈值: 不超过该 token 数时 ScatterByRank 走标量分组, 省去向量路径的固定同步开销
constexpr uint32_t SCATTER_SCALAR_MAX_BATCH = 32U;
// 小 shape 按 owner 分核: 让同一核队列内的 WQE 都发往同一 owner rank
constexpr uint32_t OWNER_ASSIGN_MAX_TOKENS = 4096U;
constexpr uint32_t OWNER_ASSIGN_MAX_RANKS = 64U;

class EngramFetchRailArch35 {
public:
    __aicore__ inline EngramFetchRailArch35() = default;

    __aicore__ inline void Init(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched, GM_ADDR sfTable,
                                GM_ADDR fetchedSf, GM_ADDR workspaceGM, AscendC::TPipe* pipe,
                                const EngramFetchTilingData* tilingData);

    template <bool HasSf>
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyContextToUb();
    __aicore__ inline void CopyIndicesToUb(uint32_t indicesBatchStart, uint32_t indicesBatchLen);
    __aicore__ inline void ScatterByRank(uint32_t batchLen);
    __aicore__ inline void ScatterTokenBatch(uint32_t tokenStart, uint32_t batchLen);
    __aicore__ inline void ScatterByRankScalar(uint32_t batchLen);
    template <bool HasSf>
    __aicore__ inline void FetchByRank(uint32_t indicesBatchStart);
    template <bool HasSf>
    __aicore__ inline void FetchByTokenRange(uint32_t numTokens);
    template <bool HasSf>
    __aicore__ inline void FetchByOwnerAssign(uint32_t numTokens);
    __aicore__ inline void CollectOwnersWithTokens(uint32_t* owners, OwnerAssignment& assignment);
    __aicore__ inline void AssignOwnersToCore(uint32_t* owners, OwnerAssignment& assignment);
    __aicore__ inline void AssignCoresToOwners(const uint32_t* owners, const OwnerAssignment& assignment,
                                               uint32_t* coreCntPerOwner);
    __aicore__ inline void LocateOwnerOfCore(uint32_t* owners, OwnerAssignment& assignment,
                                             const uint32_t* coreCntPerOwner);
    template <bool HasSf>
    __aicore__ inline void FetchAssignedOwners(const uint32_t* owners, const OwnerAssignment& assignment);
    template <bool HasSf>
    __aicore__ inline void FetchRemoteOwner(uint32_t ownerRank, uint32_t indicesBatchStart, uint32_t& activeBatchKey,
                                            uint32_t coreIdxInOwner = 0U, uint32_t coreCntOfOwner = 1U);
    __aicore__ inline uint32_t PeerIndex(uint32_t ownerRank);
    __aicore__ inline uint32_t OutSuperMachineIdx(uint32_t p);
    __aicore__ inline uint32_t OwnerNodeIdx(uint32_t ownerRank);
    template <bool HasSf>
    __aicore__ inline void LocalFetchRank(uint32_t ownerRank, uint32_t indicesBatchStart, uint32_t tokenStart,
                                          uint32_t tokenCount);
    template <bool HasSf>
    __aicore__ inline void FetchOwnerRows(uint32_t ownerRank, uint64_t channelHandle, GM_ADDR remoteBase,
                                          uint32_t peerIndex, uint32_t indicesBatchStart, uint32_t tokenStart,
                                          uint32_t tokenCount);
    template <auto const& config>
    __aicore__ inline void PrepareRead(uint64_t commHandle, uint32_t peerIndex, GM_ADDR remoteBase, GM_ADDR dst,
                                       GM_ADDR src, uint64_t len);
    __aicore__ inline void FlushPreparedReads();
    __aicore__ inline void FetchSfAll();
    __aicore__ inline void IssueLocalWave(const AscendC::LocalTensor<uint8_t>& relay, GM_ADDR tableBase,
                                          uint32_t ownerIdxStart, uint32_t rankStart, uint32_t pos, uint32_t waveLen,
                                          uint64_t hiddenBytes);
    __aicore__ inline void StoreLocalWave(const AscendC::LocalTensor<uint8_t>& relay, uint32_t rankStart,
                                          uint32_t indicesBatchStart, uint32_t pos, uint32_t waveLen,
                                          uint64_t hiddenBytes);

    AscendC::TPipe* tpipe_{nullptr};
    GM_ADDR indicesGM_{nullptr};
    GM_ADDR fetchedGM_{nullptr};
    __gm__ EngramCommContext* ctxPtr_{nullptr};

    uint32_t aivId_{0};
    uint32_t rankId_{0};
    uint32_t numRanks_{0};
    uint32_t totalBlocks_{0};
    int32_t numEntriesPerRank_{0};
    uint32_t channelsPerRank_{1};
    uint32_t ranksPerMachine_{0};
    uint32_t machineStartRank_{0};
    uint32_t machineCnt_{1};
    uint32_t ranksPerSupernode_{0};
    uint32_t supernodeStartRank_{0};
    uint32_t superStartMachine_{0};
    uint32_t machinesPerSupernode_{1};
    uint32_t outSuperMachineCnt_{0};
    uint64_t rankSlotStride_{0};
    uint64_t ubSize_{0};
    uint32_t indicesBatchSize_{0};
    uint32_t tileBytes_{TILE_BYTES_INFER_MAX};
    bool localWaveEnabled_{false};
    uint32_t localRowsPerWave_{1U};
    int64_t numTokens_{0};
    int64_t hiddenBytes_{0};

    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, RELAY_BUFFER_NUM_INFER> relayQue_;
    AscendC::TBuf<> indicesBuf_;
    AscendC::TBuf<> hcommBuf_;
    AscendC::TBuf<> rankCountsBuf_;
    AscendC::TBuf<> rankOffsetsBuf_;
    AscendC::TBuf<> tokenIdxInRankBuf_;
    AscendC::TBuf<> commBufferBuf_;
    AscendC::TBuf<> hcommHandleBuf_;
    AscendC::TBuf<> railHandleBuf_; // 本核 multiChannelHandles + rankEndpointGroup + rankChannelIndex
    AscendC::TBuf<> rankIDsBuf_;
    AscendC::TBuf<> positionsBuf_;
    AscendC::TBuf<> divisorBuf_;
    AscendC::TBuf<> maskBuf_;
    AscendC::TBuf<> hcommBatchBuf_;

    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UBC_CTP> hcomm_;
    using HcommBatchHandle = AscendC::BatchHandle<AscendC::ChannelHandle>;
    using MultiChannelBatchHandle = AscendC::BatchHandle<AscendC::MultiChannelHandle>;
    HcommBatchHandle activeBatchHandle_{};
    MultiChannelBatchHandle activeMultiBatchHandle_{};
    bool useMultiChannel_{false};
    uint32_t sharedJettyGroupCount_{0};
    uint32_t railHandleHandleU32_{0};
    uint32_t railHandleRankU32_{0};
    uint32_t preparedReadCount_{0};
    bool useOwnerAssign_{false};

    __gm__ uint8_t* sfTableGM_{nullptr};
    GM_ADDR fetchedSfGM_{nullptr};
    int64_t numSfPacks_{0};
    int64_t sfElemSize_{0};
};
__aicore__ inline void EngramFetchRailArch35::Init(GM_ADDR commContext, GM_ADDR indices, GM_ADDR fetched,
                                                   GM_ADDR sfTable, GM_ADDR fetchedSf, GM_ADDR workspaceGM,
                                                   AscendC::TPipe* pipe, const EngramFetchTilingData* tilingData)
{
    tpipe_ = pipe;
    indicesGM_ = indices;
    fetchedGM_ = fetched;
    fetchedSfGM_ = fetchedSf;
    sfTableGM_ = reinterpret_cast<__gm__ uint8_t*>(sfTable);
    aivId_ = AscendC::GetBlockIdx();
    (void)workspaceGM;

    ctxPtr_ = (__gm__ EngramCommContext*)commContext;
    rankId_ = ctxPtr_->rankId;
    numRanks_ = ctxPtr_->rankSize;
    CheckEngramSfRows(tilingData->numSfPacks, tilingData->sfTableRows, numRanks_, tilingData->numEntriesPerRank);
    channelsPerRank_ = ctxPtr_->channelsPerRank;
    ranksPerMachine_ = (ctxPtr_->ranksPerMachine != 0U) ? ctxPtr_->ranksPerMachine : numRanks_;
    machineStartRank_ = (rankId_ / ranksPerMachine_) * ranksPerMachine_;
    machineCnt_ = numRanks_ / ranksPerMachine_;
    ranksPerSupernode_ = (ctxPtr_->ranksPerSupernode != 0U) ? ctxPtr_->ranksPerSupernode : numRanks_;
    supernodeStartRank_ = (rankId_ / ranksPerSupernode_) * ranksPerSupernode_;
    superStartMachine_ = supernodeStartRank_ / ranksPerMachine_;
    machinesPerSupernode_ = ranksPerSupernode_ / ranksPerMachine_;
    outSuperMachineCnt_ = machineCnt_ - machinesPerSupernode_;
    rankSlotStride_ = ctxPtr_->rankSlotStride;
    sharedJettyGroupCount_ = ctxPtr_->sharedJettyGroupCount;
    useMultiChannel_ = sharedJettyGroupCount_ > 0U;
    if (channelsPerRank_ == 0U) {
        channelsPerRank_ = 1U;
    }

    numEntriesPerRank_ = tilingData->numEntriesPerRank;
    numTokens_ = tilingData->numTokens;
    hiddenBytes_ = tilingData->hiddenBytes;
    ubSize_ = tilingData->ubSize;
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    const uint64_t tableBytes = static_cast<uint64_t>(numEntriesPerRank_) * hiddenBytes_;
    // 本机条目指向各 rank 的槽位，远端条目指向对应机器的基址。
    const uint32_t localNode = superStartMachine_ + rankId_ - supernodeStartRank_;
    RegisterEngramRange(ctxPtr_->commBuffer[localNode], tableBytes);
    for (uint32_t owner = 0; owner < numRanks_; ++owner) {
        if (owner == rankId_) {
            continue;
        }
        const uint32_t machine = owner / ranksPerMachine_;
        const bool inSupernode = owner >= supernodeStartRank_ && owner < supernodeStartRank_ + ranksPerSupernode_;
        uint32_t node = machine;
        if (inSupernode) {
            node = superStartMachine_ + owner - supernodeStartRank_;
        } else if (machine >= superStartMachine_) {
            node += ranksPerSupernode_ - machinesPerSupernode_;
        }
        const uint64_t base = ctxPtr_->commBuffer[node];
        if (base != 0U) {
            const uint64_t offset =
                (machine == rankId_ / ranksPerMachine_) ? 0U : (owner % ranksPerMachine_) * rankSlotStride_;
            RegisterEngramRange(base + offset, tableBytes);
        }
    }
#endif

    numSfPacks_ = tilingData->numSfPacks;
    sfElemSize_ = tilingData->sfElemSize;

    const uint64_t alignedHiddenBytes = (static_cast<uint64_t>(hiddenBytes_) + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    tileBytes_ =
        alignedHiddenBytes > TILE_BYTES_INFER_MAX ? TILE_BYTES_INFER_MAX : static_cast<uint32_t>(alignedHiddenBytes);
    uint64_t sfBytes = 0U;
    if (numSfPacks_ > 0 && sfElemSize_ > 0) {
        sfBytes = static_cast<uint64_t>(numSfPacks_) * static_cast<uint64_t>(sfElemSize_);
    }
    const uint64_t sfSlot = (sfBytes + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    if (tileBytes_ > TILE_BYTES_INFER_MAX) {
        tileBytes_ = TILE_BYTES_INFER_MAX;
    }
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    AscendC::LocalTensor<uint8_t> hcommTensor = hcommBuf_.Get<uint8_t>();
    hcomm_.Init(hcommTensor, HCOMM_INIT_SIZE);

    localWaveEnabled_ = false;
    localRowsPerWave_ = 1U;
    if (hiddenBytes_ > 0 && static_cast<uint64_t>(hiddenBytes_) % UB_ALIGN == 0U &&
        static_cast<uint64_t>(hiddenBytes_) <= TILE_BYTES_INFER_MAX) {
        // 本机拷贝 wave 打包: 多行 MTE2 连续落入同一 relay buffer, 只同步一次; 要求行宽 32B 对齐。
        // 需把 relay tile 扩到 TILE_BYTES_INFER_MAX, 这里按后续各 buffer 的口径预检 UB 预算。
        const uint32_t rows = static_cast<uint32_t>(TILE_BYTES_INFER_MAX / static_cast<uint64_t>(hiddenBytes_));
        uint32_t railBufSize = 0U;
        if (useMultiChannel_) {
            uint32_t handleU32 =
                AscendC::Ceil(sharedJettyGroupCount_ * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN / sizeof(uint32_t);
            uint32_t rankU32 = AscendC::Ceil(numRanks_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN / sizeof(uint32_t);
            railBufSize = (handleU32 + 2U * rankU32) * sizeof(uint32_t);
        }
        uint32_t nodeBufSize =
            AscendC::Ceil((ranksPerSupernode_ + outSuperMachineCnt_) * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN;
        uint64_t fixedUb = HCOMM_INIT_SIZE + ENGRAM_BATCH_BUFFER_BYTES +
                           AscendC::Ceil(numRanks_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN * 2U + nodeBufSize * 2U +
                           railBufSize;
        if (rows >= 2U && fixedUb + static_cast<uint64_t>(TILE_BYTES_INFER_MAX) * RELAY_BUFFER_NUM_INFER <= ubSize_) {
            localWaveEnabled_ = true;
            localRowsPerWave_ = rows;
            tileBytes_ = TILE_BYTES_INFER_MAX;
        }
    }
    tpipe_->InitBuffer(relayQue_, RELAY_BUFFER_NUM_INFER, tileBytes_);
    tpipe_->InitBuffer(hcommBatchBuf_, ENGRAM_BATCH_BUFFER_BYTES);
    AscendC::LocalTensor<uint8_t> hcommBatchTensor = hcommBatchBuf_.Get<uint8_t>();
    AscendC::Duplicate<uint8_t>(hcommBatchTensor, 0U, ENGRAM_BATCH_BUFFER_BYTES);
    SyncFunc<AscendC::HardEvent::V_S>();

    uint32_t countsBufSize = AscendC::Ceil(numRanks_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(rankCountsBuf_, countsBufSize);
    uint32_t offsetsBufSize = AscendC::Ceil(numRanks_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(rankOffsetsBuf_, offsetsBufSize);
    uint32_t commBufferBufSize =
        AscendC::Ceil((ranksPerSupernode_ + outSuperMachineCnt_) * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(commBufferBuf_, commBufferBufSize);
    uint32_t hcommHandleBufSize =
        AscendC::Ceil((ranksPerSupernode_ + outSuperMachineCnt_) * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(hcommHandleBuf_, hcommHandleBufSize);
    uint32_t railHandleBufSize = 0U;
    if (useMultiChannel_) {
        railHandleHandleU32_ =
            AscendC::Ceil(sharedJettyGroupCount_ * sizeof(uint64_t), UB_ALIGN) * UB_ALIGN / sizeof(uint32_t);
        railHandleRankU32_ = AscendC::Ceil(numRanks_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN / sizeof(uint32_t);
        railHandleBufSize = (railHandleHandleU32_ + 2U * railHandleRankU32_) * sizeof(uint32_t);
        tpipe_->InitBuffer(railHandleBuf_, railHandleBufSize);
    }

    totalBlocks_ = AscendC::GetBlockNum();
    constexpr uint64_t ubReserved = 8U * 1024U;
    // ScatterByRank 需要：indices + tokenIdxInRank + rankIDs + positions + divisor (各4字节) + mask(每元素1字节近似)
    uint32_t bytesPerIndice = sizeof(int32_t) + sizeof(uint32_t) + sizeof(int32_t) * 3U + 1U;
    uint64_t usedUb = HCOMM_INIT_SIZE + tileBytes_ * RELAY_BUFFER_NUM_INFER + ENGRAM_BATCH_BUFFER_BYTES +
                      countsBufSize + offsetsBufSize + commBufferBufSize + hcommHandleBufSize + railHandleBufSize;
    uint64_t availableUb = (ubSize_ > usedUb + ubReserved) ? (ubSize_ - usedUb - ubReserved) : 0U;
    uint32_t maxBatchSize = static_cast<uint32_t>(availableUb / bytesPerIndice);
    uint32_t numTokens = static_cast<uint32_t>(numTokens_);
    indicesBatchSize_ = (numTokens <= maxBatchSize) ? numTokens : maxBatchSize;
    if (indicesBatchSize_ == 0U) {
        indicesBatchSize_ = 1U;
    }
    useOwnerAssign_ = (numRanks_ > 1U) && (numRanks_ <= OWNER_ASSIGN_MAX_RANKS) && (numTokens >= totalBlocks_) &&
                      (numTokens <= indicesBatchSize_) && (numTokens <= OWNER_ASSIGN_MAX_TOKENS);

    uint32_t indicesBufSize = AscendC::Ceil(indicesBatchSize_ * sizeof(int32_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(indicesBuf_, indicesBufSize);
    uint32_t tokenIdxInRankBufSize = AscendC::Ceil(indicesBatchSize_ * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(tokenIdxInRankBuf_, tokenIdxInRankBufSize);

    uint32_t compareCntMax =
        AscendC::Ceil(indicesBatchSize_ * sizeof(int32_t), ALIGNED_LEN_256) * ALIGNED_LEN_256 / sizeof(int32_t);
    uint32_t int32BufSize = compareCntMax * sizeof(int32_t);
    tpipe_->InitBuffer(rankIDsBuf_, int32BufSize);
    tpipe_->InitBuffer(positionsBuf_, int32BufSize);
    tpipe_->InitBuffer(divisorBuf_, int32BufSize);
    uint32_t maskBufSize = AscendC::Ceil(AscendC::Ceil(compareCntMax, BITS_PER_BYTE), UB_ALIGN) * UB_ALIGN;
    tpipe_->InitBuffer(maskBuf_, maskBufSize);
}

__aicore__ inline void EngramFetchRailArch35::CopyContextToUb()
{
    AscendC::LocalTensor<uint64_t> commBufferLocal = commBufferBuf_.Get<uint64_t>();
    AscendC::GlobalTensor<uint64_t> commBufferGm;
    commBufferGm.SetGlobalBuffer((__gm__ uint64_t*)&ctxPtr_->commBuffer[0]);
    AscendC::DataCopyExtParams cpComm{
        1U, (ranksPerSupernode_ + outSuperMachineCnt_) * static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<uint64_t> padComm{false, 0, 0, 0};
    AscendC::DataCopyPad(commBufferLocal, commBufferGm, cpComm, padComm);

    AscendC::LocalTensor<uint64_t> hcommHandleLocal = hcommHandleBuf_.Get<uint64_t>();
    AscendC::GlobalTensor<uint64_t> hcommHandleGm;
    hcommHandleGm.SetGlobalBuffer((__gm__ uint64_t*)&ctxPtr_->hcommHandle[0]);
    AscendC::DataCopyExtParams cpHandle{
        1U, (ranksPerSupernode_ + outSuperMachineCnt_) * static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<uint64_t> padHandle{false, 0, 0, 0};
    AscendC::DataCopyPad(hcommHandleLocal, hcommHandleGm, cpHandle, padHandle);

    if (useMultiChannel_) {
        AscendC::LocalTensor<uint32_t> railHandleLocal = railHandleBuf_.Get<uint32_t>();
        AscendC::LocalTensor<uint64_t> handleLocal = railHandleBuf_.Get<uint64_t>();
        AscendC::GlobalTensor<uint64_t> multiHandleGm;
        multiHandleGm.SetGlobalBuffer((__gm__ uint64_t*)&ctxPtr_->multiChannelHandles[aivId_ * sharedJettyGroupCount_]);
        AscendC::DataCopyExtParams cpMulti{1U, sharedJettyGroupCount_ * static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U,
                                           0U};
        AscendC::DataCopyPadExtParams<uint64_t> padMulti{false, 0, 0, 0};
        AscendC::DataCopyPad(handleLocal, multiHandleGm, cpMulti, padMulti);

        AscendC::GlobalTensor<uint32_t> epGroupGm;
        epGroupGm.SetGlobalBuffer((__gm__ uint32_t*)&ctxPtr_->rankEndpointGroup[0]);
        AscendC::DataCopyExtParams cpGroup{1U, numRanks_ * static_cast<uint32_t>(sizeof(uint32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<uint32_t> padGroup{false, 0, 0, 0};
        AscendC::DataCopyPad(railHandleLocal[railHandleHandleU32_], epGroupGm, cpGroup, padGroup);

        AscendC::GlobalTensor<uint32_t> chanIdxGm;
        chanIdxGm.SetGlobalBuffer((__gm__ uint32_t*)&ctxPtr_->rankChannelIndex[0]);
        AscendC::DataCopyPad(railHandleLocal[railHandleHandleU32_ + railHandleRankU32_], chanIdxGm, cpGroup, padGroup);
    }
}

__aicore__ inline void EngramFetchRailArch35::CopyIndicesToUb(uint32_t indicesBatchStart, uint32_t indicesBatchLen)
{
    AscendC::GlobalTensor<int32_t> indicesGlobal;
    indicesGlobal.SetGlobalBuffer((__gm__ int32_t*)indicesGM_);
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();
    AscendC::DataCopyExtParams params{1U, indicesBatchLen * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(indicesLocal, indicesGlobal[indicesBatchStart], params, pad);
}

__aicore__ inline void EngramFetchRailArch35::ScatterByRank(uint32_t batchLen)
{
    // 小 batch 时向量分组的固定开销占主导, 改走标量
    if (batchLen <= SCATTER_SCALAR_MAX_BATCH) {
        ScatterByRankScalar(batchLen);
        return;
    }
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();

    uint32_t compareCntMax =
        AscendC::Ceil(batchLen * sizeof(int32_t), ALIGNED_LEN_256) * ALIGNED_LEN_256 / sizeof(int32_t);

    AscendC::LocalTensor<int32_t> rankIDs = rankIDsBuf_.Get<int32_t>();
    AscendC::LocalTensor<int32_t> positions = positionsBuf_.Get<int32_t>();
    AscendC::LocalTensor<int32_t> divisor = divisorBuf_.Get<int32_t>();

    AscendC::ArithProgression<int32_t>(positions, 0, 1, batchLen);
    AscendC::Duplicate<int32_t>(divisor, numEntriesPerRank_, compareCntMax);
    AscendC::Duplicate<int32_t>(rankIDs, static_cast<int32_t>(numRanks_), compareCntMax);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div<int32_t>(rankIDs, indicesLocal, divisor, batchLen);
    AscendC::PipeBarrier<PIPE_V>();
    SyncFunc<AscendC::HardEvent::V_S>();

    uint32_t runningOffset = 0;
    const AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    const AscendC::LocalTensor<uint32_t> rankOffsets = rankOffsetsBuf_.Get<uint32_t>();
    const AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();
    const AscendC::LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();

    for (uint32_t p = 0U; p < ranksPerSupernode_ + outSuperMachineCnt_; ++p) {
        if (p < superStartMachine_) {
            for (uint32_t slot = 0; slot < ranksPerMachine_; ++slot) {
                GatherRankTokens(p * ranksPerMachine_ + slot, batchLen, compareCntMax, runningOffset, rankCounts,
                                 rankOffsets, tokenIdxInRank, rankIDs, positions, mask);
            }
        } else if (p < superStartMachine_ + ranksPerSupernode_) {
            GatherRankTokens(supernodeStartRank_ + p - superStartMachine_, batchLen, compareCntMax, runningOffset,
                             rankCounts, rankOffsets, tokenIdxInRank, rankIDs, positions, mask);
        } else {
            uint32_t machineIdx = OutSuperMachineIdx(p);
            for (uint32_t slot = 0; slot < ranksPerMachine_; ++slot) {
                GatherRankTokens(machineIdx * ranksPerMachine_ + slot, batchLen, compareCntMax, runningOffset,
                                 rankCounts, rankOffsets, tokenIdxInRank, rankIDs, positions, mask);
            }
        }
    }
}

// 拷一批 indices 到 UB 并按 owner rank 分组(rankCounts / rankOffsets / tokenIdxInRank)
__aicore__ inline void EngramFetchRailArch35::ScatterTokenBatch(uint32_t tokenStart, uint32_t batchLen)
{
    CopyIndicesToUb(tokenStart, batchLen);
    SyncFunc<AscendC::HardEvent::MTE2_S>();
    ScatterByRank(batchLen);
}

__aicore__ inline void EngramFetchRailArch35::ScatterByRankScalar(uint32_t batchLen)
{
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();
    AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> rankOffsets = rankOffsetsBuf_.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();

    for (uint32_t ownerRank = 0U; ownerRank < numRanks_; ++ownerRank) {
        rankCounts.SetValue(ownerRank, 0U);
    }
    for (uint32_t t = 0U; t < batchLen; ++t) {
        int32_t ownerRank = indicesLocal.GetValue(t) / static_cast<int32_t>(numEntriesPerRank_);
        if (ownerRank >= 0 && static_cast<uint32_t>(ownerRank) < numRanks_) {
            rankCounts.SetValue(ownerRank, rankCounts.GetValue(ownerRank) + 1U);
        }
    }
    uint32_t runningOffset = 0U;
    for (uint32_t ownerRank = 0U; ownerRank < numRanks_; ++ownerRank) {
        rankOffsets.SetValue(ownerRank, runningOffset);
        runningOffset += rankCounts.GetValue(ownerRank);
    }
    // 按 token 升序追加, 用 rankOffsets 作为游标; 需要第二次遍历恢复 offset
    for (uint32_t t = 0U; t < batchLen; ++t) {
        int32_t ownerRank = indicesLocal.GetValue(t) / static_cast<int32_t>(numEntriesPerRank_);
        if (ownerRank >= 0 && static_cast<uint32_t>(ownerRank) < numRanks_) {
            uint32_t cursor = rankOffsets.GetValue(ownerRank);
            tokenIdxInRank.SetValue(cursor, t);
            rankOffsets.SetValue(ownerRank, cursor + 1U);
        }
    }
    uint32_t restore = 0U;
    for (uint32_t ownerRank = 0U; ownerRank < numRanks_; ++ownerRank) {
        uint32_t cnt = rankCounts.GetValue(ownerRank);
        rankOffsets.SetValue(ownerRank, restore);
        restore += cnt;
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchByRank(uint32_t indicesBatchStart)
{
    AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    uint32_t activeBatchKey = 0U;
    const uint32_t startRank = machineStartRank_ % numRanks_;
    const uint32_t supernodeEnd = supernodeStartRank_ + ranksPerSupernode_;
    const uint32_t machineEnd = machineStartRank_ + ranksPerMachine_;
    // 远端优先：先发跨超节点 URMA 读，再发超节点内其他机，最后做本机 DataCopy，让本机拷贝与远端读重叠；
    // 跨超节点段按 machineStartRank 轮转起点，各核错开流量
    for (uint32_t k = 0U; k < numRanks_; ++k) {
        uint32_t ownerRank = startRank + k;
        if (ownerRank >= numRanks_) {
            ownerRank -= numRanks_;
        }
        const bool inSupernode = ownerRank >= supernodeStartRank_ && ownerRank < supernodeEnd;
        const bool inLocalMachine = ownerRank >= machineStartRank_ && ownerRank < machineEnd;
        if (!inSupernode && !inLocalMachine && rankCounts(ownerRank) != 0U) {
            FetchRemoteOwner<HasSf>(ownerRank, indicesBatchStart, activeBatchKey);
        }
    }
    for (uint32_t ownerRank = supernodeStartRank_; ownerRank < supernodeEnd; ++ownerRank) {
        const bool inLocalMachine = ownerRank >= machineStartRank_ && ownerRank < machineEnd;
        if (!inLocalMachine && rankCounts(ownerRank) != 0U) {
            FetchRemoteOwner<HasSf>(ownerRank, indicesBatchStart, activeBatchKey);
        }
    }
    for (uint32_t ownerRank = machineStartRank_; ownerRank < machineEnd; ++ownerRank) {
        FetchRemoteOwner<HasSf>(ownerRank, indicesBatchStart, activeBatchKey);
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    if (preparedReadCount_ > 0U) {
        FlushPreparedReads();
    }
}

// 按位置分片: 本核只处理均分到的 token 区间, 区间内按批 scatter 后遍历全部 owner
template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchByTokenRange(uint32_t numTokens)
{
    auto tokenRange = GetTokenRangeAssignment(totalBlocks_, aivId_, numTokens);
    uint32_t tokenStart = tokenRange.start;
    while (tokenStart < tokenRange.start + tokenRange.count) {
        uint32_t indicesBatchLen = indicesBatchSize_;
        if (indicesBatchLen > tokenRange.start + tokenRange.count - tokenStart) {
            indicesBatchLen = tokenRange.start + tokenRange.count - tokenStart;
        }
        ScatterTokenBatch(tokenStart, indicesBatchLen);
        FetchByRank<HasSf>(tokenStart);
        tokenStart += indicesBatchLen;
    }
}

// 按 owner 分核: 整表 scatter 一次, 各核基于同一份 rankCounts 算出相同分配(无需跨核同步), 只拉取自己负责的 owner
template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchByOwnerAssign(uint32_t numTokens)
{
    ScatterTokenBatch(0U, numTokens);
    uint32_t owners[OWNER_ASSIGN_MAX_RANKS];
    OwnerAssignment assignment;
    CollectOwnersWithTokens(owners, assignment);
    AssignOwnersToCore(owners, assignment);
    FetchAssignedOwners<HasSf>(owners, assignment);
}

// 收集有 token 的 owner: rank 序号依次写入 owners
__aicore__ inline void EngramFetchRailArch35::CollectOwnersWithTokens(uint32_t* owners, OwnerAssignment& assignment)
{
    AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    for (uint32_t ownerRank = 0U; ownerRank < numRanks_; ++ownerRank) {
        uint32_t tokenCount = rankCounts.GetValue(ownerRank);
        if (tokenCount != 0U) {
            owners[assignment.ownerCnt] = ownerRank;
            ++assignment.ownerCnt;
            assignment.totalTokens += tokenCount;
        }
    }
}

//   owner 数 > 核数: 按 aivId_ 轮转, 本核负责第 aivId_, aivId_+totalBlocks_, ... 个 owner, 该 owner 的 token
//   全部由本核拉取 owner 数 <= 核数: 每个 owner 保底 1 核, 其余核按 token 数比例分(最大余数法), 本核最多 1 个 owner, 该
//   owner 的 token 连续均分给负责它的 coreCntOfOwner 个核, 本核取第 coreIdxInOwner 段
__aicore__ inline void EngramFetchRailArch35::AssignOwnersToCore(uint32_t* owners, OwnerAssignment& assignment)
{
    if (assignment.ownerCnt == 0U) {
        return;
    }
    if (assignment.ownerCnt > totalBlocks_) {
        for (uint32_t ownerIdx = aivId_; ownerIdx < assignment.ownerCnt; ownerIdx += totalBlocks_) {
            owners[assignment.assignedCnt] = owners[ownerIdx];
            ++assignment.assignedCnt;
        }
    } else {
        uint32_t coreCntPerOwner[OWNER_ASSIGN_MAX_RANKS];
        AssignCoresToOwners(owners, assignment, coreCntPerOwner);
        LocateOwnerOfCore(owners, assignment, coreCntPerOwner);
    }
}

// 按 token 数给每个 owner 分核: 保底 1 核, 剩下的按 token 数比例取整
__aicore__ inline void EngramFetchRailArch35::AssignCoresToOwners(const uint32_t* owners,
                                                                  const OwnerAssignment& assignment,
                                                                  uint32_t* coreCntPerOwner)
{
    AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    uint32_t remainder[OWNER_ASSIGN_MAX_RANKS];
    const uint32_t freeCores = totalBlocks_ - assignment.ownerCnt;
    uint32_t assignedFreeCores = 0U;
    for (uint32_t ownerIdx = 0U; ownerIdx < assignment.ownerCnt; ++ownerIdx) {
        uint32_t scaledTokens = rankCounts.GetValue(owners[ownerIdx]) * freeCores;
        uint32_t proportionalCores = scaledTokens / assignment.totalTokens;
        coreCntPerOwner[ownerIdx] = 1U + proportionalCores;
        remainder[ownerIdx] = scaledTokens % assignment.totalTokens;
        assignedFreeCores += proportionalCores;
    }
    uint32_t leftoverCores = freeCores - assignedFreeCores;
    while (leftoverCores > 0U) {
        uint32_t bestOwnerIdx = 0U; // ownerCnt >= 1, 下标 0 一定有效
        uint32_t maxRemainder = remainder[0];
        for (uint32_t ownerIdx = 1U; ownerIdx < assignment.ownerCnt; ++ownerIdx) {
            if (remainder[ownerIdx] > maxRemainder) {
                maxRemainder = remainder[ownerIdx];
                bestOwnerIdx = ownerIdx;
            }
        }
        ++coreCntPerOwner[bestOwnerIdx];
        remainder[bestOwnerIdx] = 0U;
        --leftoverCores;
    }
}

// 按核区间定位本核负责的 owner: 核 [coreStart, coreStart + coreCntPerOwner[ownerIdx]) 都负责 owners[ownerIdx]
__aicore__ inline void EngramFetchRailArch35::LocateOwnerOfCore(uint32_t* owners, OwnerAssignment& assignment,
                                                                const uint32_t* coreCntPerOwner)
{
    uint32_t coreStart = 0U;
    for (uint32_t ownerIdx = 0U; ownerIdx < assignment.ownerCnt; ++ownerIdx) {
        if (aivId_ < coreStart + coreCntPerOwner[ownerIdx]) {
            owners[0] = owners[ownerIdx];
            assignment.coreIdxInOwner = aivId_ - coreStart;
            assignment.coreCntOfOwner = coreCntPerOwner[ownerIdx];
            assignment.assignedCnt = 1U;
            break;
        }
        coreStart += coreCntPerOwner[ownerIdx];
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchAssignedOwners(const uint32_t* owners,
                                                                  const OwnerAssignment& assignment)
{
    if (assignment.assignedCnt == 0U) {
        return;
    }
    // 通常只有 1 个 owner; owner 数超过核数时本核轮转负责多个, 换 peer 时 FetchRemoteOwner 会先提交旧批次
    uint32_t activeBatchKey = 0U;
    for (uint32_t ownerIdx = 0U; ownerIdx < assignment.assignedCnt; ++ownerIdx) {
        FetchRemoteOwner<HasSf>(owners[ownerIdx], 0U, activeBatchKey, assignment.coreIdxInOwner,
                                assignment.coreCntOfOwner);
    }
    SyncFunc<AscendC::HardEvent::MTE3_S>();
    if (preparedReadCount_ > 0U) {
        FlushPreparedReads();
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchRemoteOwner(uint32_t ownerRank, uint32_t indicesBatchStart,
                                                               uint32_t& activeBatchKey, uint32_t coreIdxInOwner,
                                                               uint32_t coreCntOfOwner)
{
    AscendC::LocalTensor<uint64_t> hcommHandleLocal = hcommHandleBuf_.Get<uint64_t>();
    AscendC::LocalTensor<uint64_t> commBufferLocal = commBufferBuf_.Get<uint64_t>();
    AscendC::LocalTensor<uint32_t> rankCounts = rankCountsBuf_.Get<uint32_t>();
    // 该 owner 的 token 连续均分给负责它的 coreCntOfOwner 个核, 本核取第 coreIdxInOwner 段; (0, 1) 即整个 owner
    const TokenRangeAssignment tokenRange =
        GetTokenRangeAssignment(coreCntOfOwner, coreIdxInOwner, rankCounts(ownerRank));
    if (tokenRange.count == 0U) {
        return;
    }
    if (ownerRank >= machineStartRank_ && ownerRank < machineStartRank_ + ranksPerMachine_) {
        LocalFetchRank<HasSf>(ownerRank, indicesBatchStart, tokenRange.start, tokenRange.count);
        return;
    }
    const uint32_t nodeIdx = OwnerNodeIdx(ownerRank);
    uint64_t channelHandle = 0;
    uint32_t peerIndex = 0;
    uint32_t batchKey = nodeIdx;
    if (useMultiChannel_) {
        AscendC::LocalTensor<uint32_t> railHandleLocal = railHandleBuf_.Get<uint32_t>();
        const uint32_t endpointGroup = railHandleLocal(railHandleHandleU32_ + ownerRank);
        AscendC::LocalTensor<uint64_t> handleLocal = railHandleBuf_.Get<uint64_t>();
        channelHandle = handleLocal(endpointGroup);
        peerIndex = railHandleLocal(railHandleHandleU32_ + railHandleRankU32_ + ownerRank);
        batchKey = aivId_ * sharedJettyGroupCount_ + endpointGroup;
    } else {
        channelHandle = hcommHandleLocal(nodeIdx);
        peerIndex = PeerIndex(ownerRank);
    }
    // 同一 jetty handle（或同一单通道）上的读累积到一个 batch，handle 切换时才 commit
    if (preparedReadCount_ > 0U && batchKey != activeBatchKey) {
        FlushPreparedReads();
    }
    activeBatchKey = batchKey;
    GM_ADDR remoteBase = (GM_ADDR)commBufferLocal(nodeIdx) + (ownerRank % ranksPerMachine_) * rankSlotStride_;
    FetchOwnerRows<HasSf>(ownerRank, channelHandle, remoteBase, peerIndex, indicesBatchStart, tokenRange.start,
                          tokenRange.count);
}

__aicore__ inline uint32_t EngramFetchRailArch35::OwnerNodeIdx(uint32_t ownerRank)
{
    if (ownerRank >= supernodeStartRank_ && ownerRank < supernodeStartRank_ + ranksPerSupernode_) {
        return superStartMachine_ + ownerRank - supernodeStartRank_;
    }
    uint32_t machineIdx = ownerRank / ranksPerMachine_;
    return (machineIdx < superStartMachine_) ? machineIdx : machineIdx + ranksPerSupernode_ - machinesPerSupernode_;
}

__aicore__ inline uint32_t EngramFetchRailArch35::OutSuperMachineIdx(uint32_t p)
{
    return (p < superStartMachine_) ? p : p - (ranksPerSupernode_ - machinesPerSupernode_);
}

template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::LocalFetchRank(uint32_t ownerRank, uint32_t indicesBatchStart,
                                                             uint32_t tokenStart, uint32_t tokenCount)
{
    AscendC::LocalTensor<uint64_t> commBufferLocal = commBufferBuf_.Get<uint64_t>();
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();
    AscendC::LocalTensor<uint32_t> rankOffsets = rankOffsetsBuf_.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();

    const uint64_t hiddenBytes = static_cast<uint64_t>(hiddenBytes_);
    uint32_t numEntriesPerRank = static_cast<uint32_t>(numEntriesPerRank_);
    uint32_t ownerIdxStart = ownerRank * numEntriesPerRank;
    uint32_t rankStart = rankOffsets(ownerRank);
    const uint32_t tokenEnd = tokenStart + tokenCount;
    const int64_t totalEntries = static_cast<int64_t>(numEntriesPerRank_) * numRanks_;

    if (localWaveEnabled_) {
        GM_ADDR tableBase = (GM_ADDR)commBufferLocal(superStartMachine_ + ownerRank - supernodeStartRank_);
        uint32_t pos = tokenStart;
        while (pos < tokenEnd) {
            uint32_t waveLen = tokenEnd - pos;
            if (waveLen > localRowsPerWave_) {
                waveLen = localRowsPerWave_;
            }
            bool hasInvalid = false;
            for (uint32_t row = 0; row < waveLen; ++row) {
                int32_t globalIdx = indicesLocal(tokenIdxInRank(rankStart + pos + row));
                if (!IsValidEntry(globalIdx, totalEntries)) {
                    hasInvalid = true;
                    break;
                }
            }
            if (!hasInvalid) {
                AscendC::LocalTensor<uint8_t> relayBuffer = relayQue_.AllocTensor<uint8_t>();
                IssueLocalWave(relayBuffer, tableBase, ownerIdxStart, rankStart, pos, waveLen, hiddenBytes);
                relayQue_.EnQue<uint8_t>(relayBuffer);
                relayBuffer = relayQue_.DeQue<uint8_t>();
                StoreLocalWave(relayBuffer, rankStart, indicesBatchStart, pos, waveLen, hiddenBytes);
                relayQue_.FreeTensor<uint8_t>(relayBuffer);
                pos += waveLen;
                continue;
            }
            for (uint32_t row = 0; row < waveLen; ++row) {
                uint32_t i = tokenIdxInRank(rankStart + pos + row);
                int32_t globalIdx = indicesLocal(i);
                if (!IsValidEntry(globalIdx, totalEntries)) {
                    continue;
                }
                uint32_t localEntryIdx = static_cast<uint32_t>(globalIdx) - ownerIdxStart;
                LocalCopySlice(relayQue_, tileBytes_, fetchedGM_ + (indicesBatchStart + i) * hiddenBytes,
                               tableBase + static_cast<uint64_t>(localEntryIdx) * hiddenBytes, hiddenBytes);
            }
            pos += waveLen;
        }
        return;
    }
    for (uint32_t tokenPos = tokenStart; tokenPos < tokenEnd; ++tokenPos) {
        uint32_t i = tokenIdxInRank(rankStart + tokenPos);
        int32_t globalIdx = indicesLocal(i);
        if (!IsValidEntry(globalIdx, totalEntries)) {
            continue;
        }
        uint32_t localEntryIdx = static_cast<uint32_t>(globalIdx) - ownerIdxStart;
        uint64_t globalTokenIdx = indicesBatchStart + i;
        LocalCopySlice(relayQue_, tileBytes_, fetchedGM_ + globalTokenIdx * hiddenBytes,
                       (GM_ADDR)commBufferLocal(superStartMachine_ + ownerRank - supernodeStartRank_) +
                           static_cast<uint64_t>(localEntryIdx) * hiddenBytes,
                       hiddenBytes);
    }
}

__aicore__ inline void EngramFetchRailArch35::IssueLocalWave(const AscendC::LocalTensor<uint8_t>& relay,
                                                             GM_ADDR tableBase, uint32_t ownerIdxStart,
                                                             uint32_t rankStart, uint32_t pos, uint32_t waveLen,
                                                             uint64_t hiddenBytes)
{
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();
    AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();
    AscendC::GlobalTensor<uint8_t> srcGm;
    srcGm.SetGlobalBuffer((__gm__ uint8_t*)tableBase);
    // hiddenBytes 已 32B 整除(localWaveEnabled_ 前提), 裸 DataCopy 的 blockLen 单位为 32B 块
    AscendC::DataCopyParams loadParams{1U, static_cast<uint16_t>(hiddenBytes / UB_ALIGN), 0U, 0U};
    for (uint32_t row = 0U; row < waveLen; ++row) {
        uint32_t i = tokenIdxInRank(rankStart + pos + row);
        uint32_t localEntryIdx = static_cast<uint32_t>(indicesLocal(i)) - ownerIdxStart;
        AscendC::DataCopy(relay[row * hiddenBytes], srcGm[static_cast<uint64_t>(localEntryIdx) * hiddenBytes],
                          loadParams);
    }
}

__aicore__ inline void EngramFetchRailArch35::StoreLocalWave(const AscendC::LocalTensor<uint8_t>& relay,
                                                             uint32_t rankStart, uint32_t indicesBatchStart,
                                                             uint32_t pos, uint32_t waveLen, uint64_t hiddenBytes)
{
    AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();
    AscendC::GlobalTensor<uint8_t> dstGm;
    dstGm.SetGlobalBuffer((__gm__ uint8_t*)fetchedGM_);
    AscendC::DataCopyParams storeParams{1U, static_cast<uint16_t>(hiddenBytes), 0U, 0U};
    for (uint32_t row = 0U; row < waveLen; ++row) {
        uint32_t i = tokenIdxInRank(rankStart + pos + row);
        AscendC::DataCopyPad(dstGm[(indicesBatchStart + i) * hiddenBytes], relay[row * hiddenBytes], storeParams);
    }
}

// rank id -> hcomm 对端表下标 peerIndex: hcomm 的 peer 列表不含自己, 比本 rank 大的对端下标要减 1
__aicore__ inline uint32_t EngramFetchRailArch35::PeerIndex(uint32_t ownerRank)
{
    return (ownerRank < rankId_) ? ownerRank : ownerRank - 1U;
}
template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::FetchOwnerRows(uint32_t ownerRank, uint64_t channelHandle,
                                                             GM_ADDR remoteBase, uint32_t peerIndex,
                                                             uint32_t indicesBatchStart, uint32_t tokenStart,
                                                             uint32_t tokenCount)
{
    AscendC::LocalTensor<int32_t> indicesLocal = indicesBuf_.Get<int32_t>();
    AscendC::LocalTensor<uint32_t> rankOffsets = rankOffsetsBuf_.Get<uint32_t>();
    AscendC::LocalTensor<uint32_t> tokenIdxInRank = tokenIdxInRankBuf_.Get<uint32_t>();

    uint64_t hiddenBytes = static_cast<uint64_t>(hiddenBytes_);
    uint32_t numEntriesPerRank = static_cast<uint32_t>(numEntriesPerRank_);

    uint32_t idxStart = ownerRank * numEntriesPerRank;
    uint32_t rankStart = rankOffsets(ownerRank);
    const uint32_t tokenEnd = tokenStart + tokenCount;
    if (tokenCount == 0U) {
        return;
    }

    uint32_t readCnt = 0U;
    const int64_t totalEntries = static_cast<int64_t>(numEntriesPerRank_) * numRanks_;

    // cqe 必须落在最后一条有效读上：非法 index 会 continue，若只按 processed 判 isLast，
    uint32_t validReads = 0U;
    for (uint32_t tokenPos = tokenStart; tokenPos < tokenEnd; ++tokenPos) {
        int32_t globalIdx = indicesLocal(tokenIdxInRank(rankStart + tokenPos));
        if (IsValidEntry(globalIdx, totalEntries)) {
            ++validReads;
        }
    }

    for (uint32_t tokenPos = tokenStart; tokenPos < tokenEnd; ++tokenPos) {
        uint32_t i = tokenIdxInRank(rankStart + tokenPos);
        int32_t globalIdx = indicesLocal(i);
        if (!IsValidEntry(globalIdx, totalEntries)) {
            continue;
        }
        uint32_t localEntryIdx = static_cast<uint32_t>(globalIdx) - idxStart;
        uint64_t globalTokenIdx = indicesBatchStart + i;
        GM_ADDR dst = fetchedGM_ + globalTokenIdx * hiddenBytes;
        GM_ADDR remoteSrcAddr = remoteBase + static_cast<uint64_t>(localEntryIdx) * hiddenBytes;
        --validReads;
        bool isLast = (validReads == 0U);
        bool needDrain = (readCnt + 1U >= HCOMM_SQ_MAX_PENDING);
        if (isLast || needDrain) {
            PrepareRead<URMA_CQE_CFG>(channelHandle, peerIndex, remoteBase, dst, remoteSrcAddr, hiddenBytes);
        } else {
            PrepareRead<URMA_UNORDERED_CFG>(channelHandle, peerIndex, remoteBase, dst, remoteSrcAddr, hiddenBytes);
        }
        ++readCnt;
        if (needDrain) {
            FlushPreparedReads();
            int32_t drainRet = 0;
            if (useMultiChannel_) {
                drainRet = hcomm_.Drain(activeMultiBatchHandle_);
            } else {
                drainRet = hcomm_.Drain(activeBatchHandle_);
            }
            ascendc_assert(drainRet == 0, "mid-stream Drain failed, ret=%d\n", drainRet);
            readCnt = 0U;
        }
    }
}

template <auto const& config>
__aicore__ inline void EngramFetchRailArch35::PrepareRead(uint64_t commHandle, uint32_t peerIndex, GM_ADDR remoteBase,
                                                          GM_ADDR dst, GM_ADDR src, uint64_t len)
{
    if (preparedReadCount_ == ENGRAM_BATCH_CAPACITY) {
        FlushPreparedReads();
    }
    if (preparedReadCount_ == 0U) {
        AscendC::LocalTensor<uint8_t> hcommBatchTensor = hcommBatchBuf_.Get<uint8_t>();
        if (useMultiChannel_) {
            activeMultiBatchHandle_ = hcomm_.MakeBatchHandle(static_cast<AscendC::MultiChannelHandle>(commHandle),
                                                             hcommBatchTensor, ENGRAM_BATCH_BUFFER_BYTES);
        } else {
            activeBatchHandle_ = hcomm_.MakeBatchHandle(static_cast<AscendC::ChannelHandle>(commHandle),
                                                        hcommBatchTensor, ENGRAM_BATCH_BUFFER_BYTES, remoteBase);
        }
    }
    if (useMultiChannel_) {
        auto& handle = hcomm_.GetHandleRef(activeMultiBatchHandle_, peerIndex, remoteBase);
        (void)hcomm_.ReadNbi<config>(handle, dst, src, static_cast<uint32_t>(len));
    } else {
        (void)hcomm_.ReadNbi<config>(activeBatchHandle_, dst, src, static_cast<uint32_t>(len));
    }
    ++preparedReadCount_;
}

__aicore__ inline void EngramFetchRailArch35::FlushPreparedReads()
{
    if (useMultiChannel_) {
        (void)hcomm_.BatchCommit(activeMultiBatchHandle_);
    } else {
        (void)hcomm_.BatchCommit(activeBatchHandle_);
    }
    preparedReadCount_ = 0U;
}

__aicore__ inline void EngramFetchRailArch35::FetchSfAll()
{
    // SF 统一后置: sfTable/fetchedSf 均为本地内存, 与 rank 路由无关, 按连续 chunk 均分到各 AIV 核
    const uint64_t sfBytes = static_cast<uint64_t>(numSfPacks_) * static_cast<uint64_t>(sfElemSize_);
    if (sfBytes == 0U) {
        return;
    }
    const uint32_t sfSlot = static_cast<uint32_t>((sfBytes + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN);
    uint32_t rowsPerTile = tileBytes_ / sfSlot;
    if (rowsPerTile == 0U) {
        rowsPerTile = 1U;
    }
    uint32_t chunkStart = 0U;
    uint32_t chunkEnd = 0U;
    const uint32_t numTokens = static_cast<uint32_t>(numTokens_);
    const uint32_t chunkCap = (numTokens + totalBlocks_ - 1U) / totalBlocks_;
    chunkStart = aivId_ * chunkCap;
    if (chunkCap == 0U || chunkStart >= numTokens) {
        return;
    }
    chunkEnd = (chunkStart + chunkCap > numTokens) ? numTokens : chunkStart + chunkCap;
    const int64_t totalEntries = static_cast<int64_t>(numEntriesPerRank_) * numRanks_;
    AscendC::LocalTensor<int32_t> idxUb = indicesBuf_.Get<int32_t>();
    AscendC::GlobalTensor<int32_t> indicesGm;
    indicesGm.SetGlobalBuffer((__gm__ int32_t*)indicesGM_);
    AscendC::GlobalTensor<uint8_t> sfDstGm;
    sfDstGm.SetGlobalBuffer((__gm__ uint8_t*)fetchedSfGM_);
    AscendC::DataCopyExtParams sfStoreParams{1U, static_cast<uint32_t>(sfBytes), 0U, 0U, 0U};

    uint32_t done = 0U;
    while (chunkStart + done < chunkEnd) {
        uint32_t curBatchLen = chunkEnd - chunkStart - done;
        if (curBatchLen > indicesBatchSize_) {
            curBatchLen = indicesBatchSize_;
        }
        FetchSfBatch(chunkStart + done, curBatchLen, rowsPerTile, sfSlot, sfBytes, totalEntries, sfTableGM_, idxUb,
                     indicesGm, sfDstGm, sfStoreParams, relayQue_);
        done += curBatchLen;
    }
}

template <bool HasSf>
__aicore__ inline void EngramFetchRailArch35::Process()
{
    if ASCEND_IS_AIV {
        if (numEntriesPerRank_ == 0 || numTokens_ == 0) {
            return;
        }
        CopyContextToUb();
        SyncFunc<AscendC::HardEvent::MTE2_S>();
        uint32_t numTokens = static_cast<uint32_t>(numTokens_);
        if (useOwnerAssign_) {
            FetchByOwnerAssign<HasSf>(numTokens);
        } else {
            FetchByTokenRange<HasSf>(numTokens);
        }
        if constexpr (HasSf) {
            FetchSfAll();
        }
    }
}

#endif

} // namespace Mc2Kernel

#endif // ENGRAM_FETCH_RAIL_ARCH35_H
