/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_ep_combine_transport.h
 * \brief Direct Combine window access, channel assignment, WQE batching and completion flags.
 */
#ifndef MOE_EP_COMBINE_TRANSPORT_H
#define MOE_EP_COMBINE_TRANSPORT_H

#include <cstddef>

#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"

#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define ENABLE_MOE_EP_COMBINE_KERNEL
#endif

#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/hccl/hccl.h"
#if __has_include("adv_api/hcomm/hcomm.h")
#include "adv_api/hcomm/hcomm.h"
#endif

#include "moe_ep_combine_tiling_key.h"
#include "../../common/op_kernel/mc2_distribute_base.h"
#include "../../common/op_kernel/mc2_kernel_utils.h"
#include "../../common/op_kernel/mc2_kernel_context.h"
#include "../../common/moe/op_kernel/moe_ep_exception_dump_writer.h"

#include "moe_ep_combine_base.h"
#include "moe_ep_combine_tiling.h"

namespace MoeEpCombineImpl {

#if defined(ENABLE_MOE_EP_COMBINE_KERNEL)

using namespace AscendC;
using namespace MoeEpCombineLayout;

static constexpr uint32_t WIN_ADDR_ALIGN = 512;
// SQ holds 32768 WQEBBs. The token that pushes the pending count past 32767 carries a CQE and drains
// (drain fires exactly when the count reaches 32768, for both the 1-WQEBB and 2-WQEBB token paths).
static constexpr uint32_t HCOMM_SQ_MAX_PENDING = 32767U;
// PR 111 requires each committed batch to contain fewer WQEBBs than the SQ depth.
static constexpr uint32_t HCOMM_BATCH_CAPACITY = 256;
static constexpr uint32_t HCOMM_PLAIN_WRITE_WQE_BYTES = 64;
static_assert(HCOMM_BATCH_BYTES == HCOMM_BATCH_CAPACITY * HCOMM_PLAIN_WRITE_WQE_BYTES);
constexpr uint64_t UB_ALIGN = 32UL;
static constexpr struct UrmaWqeEntry DEFAULT_WQE_CONFIG = {.odr = 5, .fence = 1, .se = 0, .cqe = 0, .inlineEn = 0};
static constexpr struct UrmaWqeEntry DEFAULT_CQE_WQE_CONFIG = {.odr = 5, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 0};
static constexpr struct UrmaWqeEntry CHANNEL_FLAG_WQE_CONFIG = {.odr = 6, .fence = 1, .se = 0, .cqe = 0, .inlineEn = 0};

struct CombineRankAssignment {
    uint32_t firstRank;
    uint32_t rankStride;
    uint32_t channel;
    uint32_t cores;
};

class MoeEpCombineDirectTransport {
public:
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR tilingGM, TPipe* pipe, const MoeEpCombineInfo* tilingData);
    __aicore__ inline CombineRankAssignment GetRankAssignment() const;
    __aicore__ inline uint32_t ResolveRank(uint32_t index, bool rotate) const;
    __aicore__ inline void NotifyCompletion(const CombineRankAssignment& assignment, bool rotate = false);
    __aicore__ inline uint32_t GetEpRankId() const;
    __aicore__ inline GM_ADDR GetWindowAddr(uint32_t rankId, uint64_t offset) const;

    __aicore__ inline void BeginPreparedWrites(uint32_t dstRank, uint32_t channelIndex);
    __aicore__ inline void FlushPreparedWrites(bool keepHandle = false);
    __aicore__ inline void DrainPreparedWrites();
    __aicore__ inline bool WouldExceedBatchCapacity(uint32_t wqebbs) const;
    __aicore__ inline void AccountWrites(uint32_t wqebbs);

    // Ordinary Combine accounts for a whole run at once. Local Reduce queues individual contiguous writes.
    template <auto const& config>
    __aicore__ inline void WriteNbi(GM_ADDR dst, GM_ADDR src, uint64_t bytes);
    template <auto const& config>
    __aicore__ inline void WriteNbi(GM_ADDR dst, AscendC::BufDesc* src, uint32_t count);
    template <auto const& config>
    __aicore__ inline void PrepareWrite(GM_ADDR dst, GM_ADDR src, uint64_t len);

private:
    __aicore__ inline void InitFlagSource();
    __aicore__ inline void SendChannelFlag(uint32_t dstRank, uint32_t channelIndex);
    __aicore__ inline void EnsureHcommInitialized();

    __gm__ Mc2Aclnn::MoeCommContext* mc2Context_{nullptr};
    uint32_t epRankId_{0}; // Local EP rank executing Combine, i.e. the sender rank.
    uint32_t epWorldSize_{0};
    uint32_t channelsPerRank_{1};
    uint32_t aivNum_{0};
    uint64_t flagOffset_{0};
    TBuf<> readStateBuf_;
    TBuf<> hcommBuf_;
    TBuf<TPosition::VECOUT> hcommBatchBuf_;
    LocalTensor<uint8_t> hcommTensor_;
    LocalTensor<uint8_t> hcommBatchTensor_;
    AscendC::Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
    using HcommBatchHandle = AscendC::BatchHandle<AscendC::ChannelHandle>;
    GM_ADDR winRankAddr_[Mc2Aclnn::HCCL_MAX_RANK_SIZE];
    GM_ADDR flagSourceWinAddr_{nullptr};
    HcommBatchHandle activeBatchHandle_{};
    uint64_t activeBatchChannel_{0};
    uint32_t preparedWriteCount_{0};
    bool hcommInitialized_{false};
    bool activeBatchInitialized_{false};
};

__aicore__ inline uint32_t MoeEpCombineDirectTransport::GetEpRankId() const
{
    return epRankId_;
}

__aicore__ inline GM_ADDR MoeEpCombineDirectTransport::GetWindowAddr(uint32_t rankId, uint64_t offset) const
{
    return winRankAddr_[rankId] + offset;
}

__aicore__ inline void MoeEpCombineDirectTransport::DrainPreparedWrites()
{
    FlushPreparedWrites(true);
    // Subsequent writes reuse this handle and its local SQ/CQ cursors.
    (void)hcomm_.Drain(activeBatchHandle_);
}

__aicore__ inline bool MoeEpCombineDirectTransport::WouldExceedBatchCapacity(uint32_t wqebbs) const
{
    return preparedWriteCount_ + wqebbs > HCOMM_BATCH_CAPACITY;
}

__aicore__ inline void MoeEpCombineDirectTransport::AccountWrites(uint32_t wqebbs)
{
    preparedWriteCount_ += wqebbs;
}

template <auto const& config>
__aicore__ inline void MoeEpCombineDirectTransport::WriteNbi(GM_ADDR dst, GM_ADDR src, uint64_t bytes)
{
    (void)hcomm_.WriteNbi<config>(activeBatchHandle_, dst, src, bytes);
}

template <auto const& config>
__aicore__ inline void MoeEpCombineDirectTransport::WriteNbi(GM_ADDR dst, AscendC::BufDesc* src, uint32_t count)
{
    (void)hcomm_.WriteNbi<config>(activeBatchHandle_, dst, src, count);
}

__aicore__ inline void MoeEpCombineDirectTransport::Init(GM_ADDR context, GM_ADDR tilingGM, TPipe* pipe,
                                                         const MoeEpCombineInfo* tilingData)
{
    epWorldSize_ = tilingData->cfg.epWorldSize;
    aivNum_ = tilingData->aivNum;
    pipe->InitBuffer(hcommBuf_, HCOMM_INIT_BYTES);
    pipe->InitBuffer(hcommBatchBuf_, HCOMM_BATCH_BYTES);
    pipe->InitBuffer(readStateBuf_, WIN_ADDR_ALIGN);
    mc2Context_ = reinterpret_cast<__gm__ Mc2Aclnn::MoeCommContext*>(context);
    epRankId_ = mc2Context_->epRankId;
    channelsPerRank_ = mc2Context_->channelsPerRank == 0U ? 1U : mc2Context_->channelsPerRank;
    for (uint32_t rank = 0U; rank < epWorldSize_; ++rank) {
        winRankAddr_[rank] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer[rank]);
    }
    flagOffset_ = tilingData->combineStateWinOffset;
    flagSourceWinAddr_ = GetWindowAddr(epRankId_, tilingData->combineFlagSourceWinOffset);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    // Register OOM address.
    uint64_t totalWinSizeEp = tilingData->totalWinSizeEp;
    OOMCheckAddrRange<uint8_t>(reinterpret_cast<__gm__ uint8_t*>(mc2Context_->epHcclBuffer[epRankId_]), totalWinSizeEp);
    OOMCheckAddrRange<uint8_t>(tilingGM, sizeof(MoeEpCombineTilingData));
    for (uint32_t rankId = 0; rankId < epWorldSize_; ++rankId) {
        if (rankId != epRankId_) {
            OOMCheckAddrRange<uint8_t>(reinterpret_cast<__gm__ uint8_t*>(mc2Context_->epHcclBuffer[rankId]),
                                       totalWinSizeEp);
        }
    }
#endif
    constexpr size_t metadataOffset =
        offsetof(MoeEpCombineTilingData, moeEpCombineInfo) + offsetof(MoeEpCombineInfo, dumpMetadata);
    MoeEpExceptionDump::WriteMetadata(context, tilingGM + metadataOffset);
}

__aicore__ inline void MoeEpCombineDirectTransport::EnsureHcommInitialized()
{
    if (hcommInitialized_) {
        return;
    }
    hcommTensor_ = hcommBuf_.Get<uint8_t>();
    hcomm_.Init(hcommTensor_, HCOMM_INIT_BYTES);
    hcommBatchTensor_ = hcommBatchBuf_.Get<uint8_t>();
    Duplicate<uint8_t>(hcommBatchTensor_, 0U, HCOMM_BATCH_BYTES);
    SyncFunc<AscendC::HardEvent::V_S>();
    hcommInitialized_ = true;
}

__aicore__ inline void MoeEpCombineDirectTransport::FlushPreparedWrites(bool keepHandle)
{
    if (preparedWriteCount_ != 0) {
        (void)hcomm_.BatchCommit(activeBatchHandle_);
        preparedWriteCount_ = 0;
    }
    if (!keepHandle) {
        activeBatchHandle_ = {};
        activeBatchChannel_ = 0;
        activeBatchInitialized_ = false;
    }
}

__aicore__ inline void MoeEpCombineDirectTransport::BeginPreparedWrites(uint32_t dstRank, uint32_t channelIndex)
{
    EnsureHcommInitialized();
    uint64_t commHandle = mc2Context_->hcommHandle[dstRank * channelsPerRank_ + channelIndex];
    if (activeBatchInitialized_ && activeBatchChannel_ == commHandle) {
        return;
    }
    if (activeBatchInitialized_) {
        FlushPreparedWrites();
    }
    activeBatchHandle_ =
        hcomm_.MakeBatchHandle(commHandle, hcommBatchTensor_, HCOMM_BATCH_BYTES, winRankAddr_[dstRank]);
    activeBatchChannel_ = commHandle;
    activeBatchInitialized_ = true;
}

template <auto const& config>
__aicore__ inline void MoeEpCombineDirectTransport::PrepareWrite(GM_ADDR dst, GM_ADDR src, uint64_t len)
{
    // Single-SGE WQE occupies 1 WQEBB (64 bytes).
    if (WouldExceedBatchCapacity(1U)) {
        FlushPreparedWrites(true);
    }
    WriteNbi<config>(dst, src, len);
    AccountWrites(1U);
}

__aicore__ inline void MoeEpCombineDirectTransport::SendChannelFlag(uint32_t dstRank, uint32_t channelIndex)
{
    const uint64_t flagIndex = static_cast<uint64_t>(epRankId_) * channelsPerRank_ + channelIndex;
    GM_ADDR flagAddr = GetWindowAddr(dstRank, flagOffset_ + flagIndex * WIN_ADDR_ALIGN);
    if (dstRank == epRankId_) {
        GlobalTensor<uint64_t> localFlag;
        localFlag.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(flagAddr));
        localFlag.SetValue(0, 1U);
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(localFlag);
        return;
    }
    BeginPreparedWrites(dstRank, channelIndex);
    PrepareWrite<CHANNEL_FLAG_WQE_CONFIG>(flagAddr, flagSourceWinAddr_, WIN_ADDR_ALIGN);
}

__aicore__ inline void MoeEpCombineDirectTransport::InitFlagSource()
{
    if (GetBlockIdx() != 0U) {
        return;
    }
    LocalTensor<uint64_t> flagTensor = readStateBuf_.Get<uint64_t>();
    Duplicate<uint64_t>(flagTensor, 1U, WIN_ADDR_ALIGN / sizeof(uint64_t));
    SyncFunc<AscendC::HardEvent::V_MTE3>();
    // Reinitialize to the same constant for standalone combine as well; no receive/clear path touches this slot.
    GlobalTensor<uint64_t> flagSource;
    flagSource.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(flagSourceWinAddr_));
    DataCopy(flagSource, flagTensor, WIN_ADDR_ALIGN / sizeof(uint64_t));
    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

__aicore__ inline void SplitCombineRange(uint64_t rangeBegin, uint64_t rangeEnd, uint32_t coreCount, uint32_t coreIndex,
                                         uint64_t& coreBegin, uint64_t& coreEnd)
{
    if (rangeBegin >= rangeEnd || coreCount == 0U || coreIndex >= coreCount) {
        coreBegin = rangeBegin;
        coreEnd = rangeBegin;
        return;
    }
    uint64_t count = rangeEnd - rangeBegin;
    uint64_t base = count / coreCount;
    uint64_t remainder = count % coreCount;
    uint64_t prefix = static_cast<uint64_t>(coreIndex) * base +
                      ((static_cast<uint64_t>(coreIndex) < remainder) ? coreIndex : remainder);
    uint64_t coreCountValue = base + ((static_cast<uint64_t>(coreIndex) < remainder) ? 1U : 0U);
    coreBegin = rangeBegin + prefix;
    coreEnd = coreBegin + coreCountValue;
}

__aicore__ inline CombineRankAssignment MoeEpCombineDirectTransport::GetRankAssignment() const
{
    if (aivNum_ == 0U || epWorldSize_ == 0U) {
        return {};
    }
    const uint32_t core = GetBlockIdx();
    if (aivNum_ < epWorldSize_) {
        return {core, aivNum_, 0U, 1U};
    }
    if (aivNum_ > epWorldSize_ * channelsPerRank_) {
        // Assign one AIV per remote channel. Remaining AIVs share the local rank.
        const uint32_t remoteCores = (epWorldSize_ - 1U) * channelsPerRank_;
        if (core >= remoteCores) {
            return {epRankId_, epWorldSize_, core - remoteCores, aivNum_ - remoteCores};
        }
        const uint32_t peer = core / channelsPerRank_;
        return {peer < epRankId_ ? peer : peer + 1U, epWorldSize_, core % channelsPerRank_, channelsPerRank_};
    }
    const uint32_t base = aivNum_ / epWorldSize_;
    const uint32_t remainder = aivNum_ % epWorldSize_;
    uint32_t firstCore = 0U;
    for (uint32_t rank = 0U; rank < epWorldSize_; ++rank) {
        const uint32_t cores = base + (rank < remainder ? 1U : 0U);
        if (core < firstCore + cores) {
            return {rank, epWorldSize_, core - firstCore, cores};
        }
        firstCore += cores;
    }
    return {};
}

__aicore__ inline uint32_t MoeEpCombineDirectTransport::ResolveRank(uint32_t index, bool rotate) const
{
    // Only the serial schedule has exactly one channel per destination on every source.
    // Rotate its first wave by sender and put self last. The physical handle stays bound to its peer.
    if (!rotate || aivNum_ >= epWorldSize_) {
        return index;
    }
    const uint32_t rank = epRankId_ + 1U + index;
    return rank >= epWorldSize_ ? rank - epWorldSize_ : rank;
}

__aicore__ inline void MoeEpCombineDirectTransport::NotifyCompletion(const CombineRankAssignment& assignment,
                                                                     bool rotate)
{
    InitFlagSource();
    SyncAll<true>();
    if (assignment.channel < channelsPerRank_) {
        for (uint32_t dst = assignment.firstRank; dst < epWorldSize_; dst += assignment.rankStride) {
            SendChannelFlag(ResolveRank(dst, rotate), assignment.channel);
        }
    }
    FlushPreparedWrites();
}

#endif
} // namespace MoeEpCombineImpl
#endif // MOE_EP_COMBINE_TRANSPORT_H
