/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ENGRAM_TRAIN_SHARED_JETTY_H
#define ENGRAM_TRAIN_SHARED_JETTY_H

#include "moe_engram_checks.h"
#include "moe_engram_comm_context.h"
#include "moe_engram_window.h"
#include "adv_api/hcomm/hcomm.h"

namespace Mc2Kernel {

// Initialize before posting. Callers must check each post result and own any retry or final error report.
// Submit and Drain are safe on idle cores that never initialized a queue.
template <uint32_t Order>
class EngramSharedJetty {
public:
    using Comm = AscendC::Hcomm<AscendC::COMM_PROTOCOL_UBC_CTP>;
    static constexpr uint32_t BATCH_BYTES = EngramWindow::TRAIN_JETTY_BYTES;

    __aicore__ inline void Init(AscendC::TPipe& pipe, Comm& comm, __gm__ const EngramCommContext* context,
                                uint32_t core)
    {
        ENGRAM_COMM_CHECK(context != nullptr, "Missing Engram shared Jetty context for AIV %u\n", core);
        ENGRAM_COMM_CHECK(core < ENGRAM_RAIL_SHARED_JETTY_MAX, "Engram shared Jetty core out of bounds: %u\n", core);
        const auto handle = static_cast<AscendC::MultiChannelHandle>(context->multiChannelHandles[core]);
        ENGRAM_COMM_CHECK(handle != AscendC::MultiChannelHandle{}, "Missing Engram shared Jetty for AIV %u\n", core);
        pipe.InitBuffer(batchBuffer_, BATCH_BYTES);
        auto buffer = batchBuffer_.Get<uint8_t>();
        const auto mutexId = AscendC::AllocMutexID();
        AscendC::Mutex::Lock<PIPE_V>(mutexId);
        AscendC::Duplicate<uint8_t>(buffer, 0U, BATCH_BYTES);
        AscendC::Mutex::Unlock<PIPE_V>(mutexId);
        AscendC::Mutex::Lock<PIPE_S>(mutexId);
        batch_ = comm.MakeBatchHandle(handle, buffer, BATCH_BYTES);
        AscendC::Mutex::Unlock<PIPE_S>(mutexId);
        AscendC::ReleaseMutexID(mutexId);
        context_ = context;
        comm_ = &comm;
        queued_ = 0U;
        outstanding_ = 0U;
    }

    __aicore__ inline void CheckInitialized() const
    {
        ENGRAM_COMM_CHECK(comm_ != nullptr, "Engram shared Jetty not initialized: aiv=%u\n", AscendC::GetBlockIdx());
    }

    __aicore__ inline void InitIfNeeded(AscendC::TPipe& pipe, Comm& comm, __gm__ const EngramCommContext* context,
                                        uint32_t core)
    {
        if (comm_ == nullptr) {
            Init(pipe, comm, context, core);
        }
    }

    // Index and embedding batches may commit without a CQE. With ODR 6 and fence=1, the signaled peer tail
    // or SQ limit covers preceding writes on this SQ. Submit alone does not establish completion.
    template <bool IsEmbedding = false>
    [[nodiscard]] __aicore__ inline int32_t WriteForwardData(uint32_t peer, GM_ADDR dst, GM_ADDR src, uint64_t bytes,
                                                             GM_ADDR notify, uint64_t value, bool isLast)
    {
        auto& ref = GetPeerRef(peer);
        const bool needCqe = isLast || outstanding_ + 1U == MAX_OUTSTANDING;
        const int32_t ret = needCqe ? comm_->WriteWithNotifyNbi<CQE_CONFIG>(ref, dst, src, bytes, notify, value) :
                                      comm_->WriteWithNotifyNbi<DATA_CONFIG>(ref, dst, src, bytes, notify, value);
        return Record(ret, IsEmbedding && queued_ + 1U >= EMBEDDING_SUBMIT_INTERVAL);
    }

    // SendCount signals each peer. Gradient exchange also requests a completion at each full batch.
    [[nodiscard]] __aicore__ inline int32_t WriteNotify(uint32_t peer, GM_ADDR dst, GM_ADDR src, uint64_t bytes,
                                                        GM_ADDR notify, uint64_t value, bool isLast)
    {
        auto& ref = GetPeerRef(peer);
        const bool needCqe = isLast || queued_ + 1U == BATCH_CAPACITY || outstanding_ + 1U == MAX_OUTSTANDING;
        const int32_t ret = needCqe ? comm_->WriteWithNotifyNbi<CQE_CONFIG>(ref, dst, src, bytes, notify, value) :
                                      comm_->WriteWithNotifyNbi<DATA_CONFIG>(ref, dst, src, bytes, notify, value);
        return Record(ret);
    }

    [[nodiscard]] __aicore__ inline int32_t Write(uint32_t peer, GM_ADDR dst, GM_ADDR src, uint64_t bytes)
    {
        auto& ref = GetPeerRef(peer);
        const int32_t ret = comm_->WriteNbi<CQE_CONFIG>(ref, dst, src, bytes);
        return Record(ret);
    }

    [[nodiscard]] __aicore__ inline int32_t ReadCredit(uint32_t peer, GM_ADDR dst, GM_ADDR src, uint32_t bytes)
    {
        auto& ref = GetPeerRef(peer);
        const int32_t ret = comm_->ReadNbi<CQE_CONFIG>(ref, dst, src, bytes);
        return Record(ret, true);
    }

    __aicore__ inline void Submit()
    {
        if (queued_ != 0U) {
            const int32_t ret = comm_->BatchCommit(batch_);
            ENGRAM_COMM_CHECK(
                ret == 0,
                "Engram shared Jetty BatchCommit failed: ret=%d, rank=%u, aiv=%u, queued=%u, outstanding=%u\n", ret,
                context_->rankId, AscendC::GetBlockIdx(), queued_, outstanding_);
            queued_ = 0U;
        }
    }

    __aicore__ inline void Drain()
    {
        Submit();
        if (outstanding_ != 0U) {
            const int32_t ret = comm_->Drain(batch_);
            ENGRAM_COMM_CHECK(ret == 0,
                              "Engram shared Jetty Drain failed: ret=%d, rank=%u, aiv=%u, queued=%u, outstanding=%u\n",
                              ret, context_->rankId, AscendC::GetBlockIdx(), queued_, outstanding_);
            outstanding_ = 0U;
        }
    }

private:
    __aicore__ inline auto& GetPeerRef(uint32_t peer)
    {
        ascendc_assert(comm_ != nullptr, "Engram shared Jetty post before Init");
        return comm_->GetHandleRef(batch_, PeerIndex(peer), RemoteWindow(peer));
    }

    __aicore__ inline uint32_t PeerIndex(uint32_t peer) const
    {
        const uint32_t self = context_->rankId;
        return peer < self ? peer : peer - 1U;
    }

    __aicore__ inline GM_ADDR RemoteWindow(uint32_t peer) const
    {
        return reinterpret_cast<GM_ADDR>(context_->commBuffer[peer]);
    }

    [[nodiscard]] __aicore__ inline int32_t Record(int32_t ret, bool forceSubmit = false)
    {
        if (ret != 0) {
            return ret;
        }
        ++queued_;
        ++outstanding_;
        if (outstanding_ == MAX_OUTSTANDING) {
            Drain();
        } else if (forceSubmit || queued_ == BATCH_CAPACITY) {
            Submit();
        }
        return ret;
    }

    // A 32-byte notify extends the single-SGE WQE to 96 bytes. Budget two WQEBBs even for mixed credit reads.
    static constexpr uint32_t MAX_WQEBBS_PER_REQUEST = 2U;
    static constexpr uint32_t BATCH_CAPACITY = BATCH_BYTES / (ENGRAM_WQEBB_BYTES * MAX_WQEBBS_PER_REQUEST);
    static constexpr uint32_t EMBEDDING_SUBMIT_INTERVAL = 2U;
    static constexpr uint32_t MAX_OUTSTANDING = ENGRAM_SQ_WQEBB_BUDGET / MAX_WQEBBS_PER_REQUEST;
    static constexpr AscendC::UrmaWqeEntry DATA_CONFIG = {
        .odr = Order,
        .fence = 1,
        .se = 0,
        .cqe = 0,
        .inlineEn = 0,
    };
    static constexpr AscendC::UrmaWqeEntry CQE_CONFIG = {
        .odr = Order,
        .fence = 1,
        .se = 0,
        .cqe = 1,
        .inlineEn = 0,
    };

    AscendC::TBuf<> batchBuffer_;
    Comm* comm_{nullptr};
    AscendC::BatchHandle<AscendC::MultiChannelHandle> batch_{};
    __gm__ const EngramCommContext* context_{nullptr};
    uint32_t queued_{0};
    uint32_t outstanding_{0};
};

constexpr uint32_t ENGRAM_TRAIN_URMA_ODR = 6U;
using EngramTrainSharedJetty = EngramSharedJetty<ENGRAM_TRAIN_URMA_ODR>;

} // namespace Mc2Kernel

#endif
