/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cassert>
#include "engram_kernel_operator_stub.h"
#include "engram_fetch_grad_tiling_data.h"
#include "../../../../engram_fetch/op_kernel/engram_fetch_tiling_data.h"
#include "engram_window.h"

#define ASCEND_IS_AIV (true)
#define ascendc_assert(...) ((void)0)

enum Pipe {
    PIPE_V,
    PIPE_S
};

namespace AscendC {
uint32_t GetBlockIdx()
{
    return 3U;
}
constexpr int COMM_PROTOCOL_UBC_CTP = 0;
constexpr int HCOMM_SUCCESS = 0;
using MultiChannelHandle = uint64_t;
template <class T>
struct BatchHandle {
    T id;
};
struct UrmaWqeEntry {
    int odr;
    int fence;
    int se;
    int cqe;
    int inlineEn;
};
using MutexID = uint8_t;
constexpr MutexID BATCH_MUTEX_ID = 7;
enum class InitStage {
    IDLE,
    ALLOCATED,
    VECTOR_LOCKED,
    CLEARED,
    VECTOR_RELEASED,
    SCALAR_LOCKED,
    HANDLE_CREATED,
    SCALAR_RELEASED
};
InitStage initStage = InitStage::IDLE;

MutexID AllocMutexID()
{
    assert(initStage == InitStage::IDLE);
    initStage = InitStage::ALLOCATED;
    return BATCH_MUTEX_ID;
}

struct Mutex {
    template <Pipe pipe>
    static void Lock(MutexID id)
    {
        assert(id == BATCH_MUTEX_ID);
        assert(initStage == (pipe == PIPE_V ? InitStage::ALLOCATED : InitStage::VECTOR_RELEASED));
        initStage = pipe == PIPE_V ? InitStage::VECTOR_LOCKED : InitStage::SCALAR_LOCKED;
    }

    template <Pipe pipe>
    static void Unlock(MutexID id)
    {
        assert(id == BATCH_MUTEX_ID);
        assert(initStage == (pipe == PIPE_V ? InitStage::CLEARED : InitStage::HANDLE_CREATED));
        initStage = pipe == PIPE_V ? InitStage::VECTOR_RELEASED : InitStage::SCALAR_RELEASED;
    }
};

void ReleaseMutexID(MutexID id)
{
    assert(id == BATCH_MUTEX_ID && initStage == InitStage::SCALAR_RELEASED);
    initStage = InitStage::IDLE;
}

template <class T>
struct LocalTensor {
    T* data;
};
template <class T>
void Duplicate(LocalTensor<T> tensor, T value, uint32_t count)
{
    assert(initStage == InitStage::VECTOR_LOCKED);
    std::fill_n(tensor.data, count, value);
    initStage = InitStage::CLEARED;
}

template <class = void>
struct TBuf {
    std::vector<uint8_t> bytes;
    template <class T>
    LocalTensor<T> Get()
    {
        return {reinterpret_cast<T*>(bytes.data())};
    }
};

struct TPipe {
    uint32_t used = 0;
    void InitBuffer(TBuf<>& buffer, uint32_t bytes)
    {
        assert(bytes != 0 && bytes % Mc2Kernel::UB_ALIGN == 0);
        used += bytes;
        buffer.bytes.resize(bytes, 0xff);
    }
};

template <int>
struct Hcomm {
    using Batch = BatchHandle<MultiChannelHandle>;
    uint32_t staged = 0;
    uint32_t outstanding = 0;
    uint32_t commits = 0;
    uint32_t drains = 0;
    uint32_t attempts = 0;
    uint32_t failures = 0;
    uint32_t peer = 0;
    uint32_t completions = 0;
    uint32_t batchInits = 0;
    int commitStatus = 0;
    int drainStatus = 0;
    int expectedOdr = 6;
    bool lastSignaled = false;
    bool allowUnsignaledCommit = false;
    GM_ADDR window = nullptr;
    uint32_t reads = 0;

    int Init(LocalTensor<uint8_t>, uint32_t)
    {
        return HCOMM_SUCCESS;
    }
    Batch MakeBatchHandle(uint64_t handle, LocalTensor<uint8_t> buffer, uint32_t bytes)
    {
        assert(initStage == InitStage::SCALAR_LOCKED);
        assert(handle == 35 && bytes == 1024);
        assert(std::all_of(buffer.data, buffer.data + bytes, [](uint8_t value) { return value == 0; }));
        initStage = InitStage::HANDLE_CREATED;
        ++batchInits;
        return {handle};
    }
    Batch& GetHandleRef(Batch& batch, uint32_t index, GM_ADDR base)
    {
        assert(initStage == InitStage::IDLE);
        assert(batch.id == 35);
        peer = index;
        window = base;
        return batch;
    }
    int Issue(bool cqe)
    {
        ++attempts;
        if (attempts <= failures) {
            return 1;
        }
        ++staged;
        ++outstanding;
        assert(staged <= 8 && outstanding <= 16383);
        lastSignaled = cqe;
        completions += cqe;
        return 0;
    }
    template <auto const& cfg>
    int WriteNbi(Batch&, GM_ADDR, GM_ADDR, uint64_t)
    {
        assert(cfg.odr == expectedOdr && cfg.fence && cfg.cqe);
        return Issue(cfg.cqe);
    }
    template <auto const& cfg>
    int ReadNbi(Batch&, GM_ADDR, GM_ADDR, uint32_t bytes)
    {
        assert(cfg.odr == expectedOdr && cfg.fence && cfg.cqe && bytes == sizeof(int32_t));
        ++reads;
        return Issue(cfg.cqe);
    }
    template <auto const& cfg>
    int WriteWithNotifyNbi(Batch&, GM_ADDR, GM_ADDR, uint64_t, GM_ADDR, uint64_t)
    {
        assert(cfg.odr == expectedOdr && cfg.fence);
        return Issue(cfg.cqe);
    }
    template <bool, int, int, auto const& cfg>
    int WriteWithNotifyNbi(uint64_t, GM_ADDR, GM_ADDR, uint64_t, GM_ADDR, uint64_t)
    {
        assert(cfg.odr == 5 && cfg.fence && cfg.cqe);
        return ++attempts <= failures ? 1 : 0;
    }
    int BatchCommit(Batch&)
    {
        assert(staged > 0 && (lastSignaled || allowUnsignaledCommit));
        if (commitStatus != 0) {
            return commitStatus;
        }
        staged = 0;
        ++commits;
        return 0;
    }
    int Drain(Batch&)
    {
        assert(!staged && outstanding > 0 && lastSignaled);
        if (drainStatus != 0) {
            return drainStatus;
        }
        outstanding = 0;
        ++drains;
        return 0;
    }
    int Drain(uint64_t)
    {
        ++drains;
        return drainStatus;
    }
};
} // namespace AscendC

#include "moe_engram_train_shared_jetty.h"

using namespace Mc2Kernel;
using namespace AscendC;
#include "config.inc"

template <class Jetty>
struct TrainingFixture {
    uint8_t memory[2048]{};
    EngramCommContext context{};
    typename Jetty::Comm comm;
    Jetty sharedJetty_;
    TPipe pipe;

    TrainingFixture()
    {
        context.rankId = 1;
        context.rankSize = 4;
        context.multiChannelHandles[3] = 35;
        for (uint32_t i = 0; i < context.rankSize; ++i) {
            context.commBuffer[i] = reinterpret_cast<uint64_t>(memory + i);
        }
    }
    void Init()
    {
        sharedJetty_.Init(pipe, comm, &context, 3);
    }
    void Write(uint32_t rank)
    {
        assert(sharedJetty_.Write(rank, memory, memory, 32) == 0);
    }
    void WriteData(uint32_t rank, bool isLast)
    {
        assert(sharedJetty_.WriteNotify(rank, memory, memory, 32, memory, 1, isLast) == 0);
    }
};

using Training = TrainingFixture<EngramTrainSharedJetty>;

struct Gradient : TrainingFixture<EngramGradSharedJetty> {
    Gradient()
    {
        comm.expectedOdr = 5;
    }
};

void TestCredits()
{
    Training training;
    training.sharedJetty_.Submit();
    training.sharedJetty_.Drain();
    training.Init();
    training.WriteData(0, false);
    assert(training.comm.peer == 0 && training.comm.window == training.memory);
    training.comm.failures = training.comm.attempts + 1;
    assert(training.sharedJetty_.ReadCredit(3, training.memory, training.memory, 4) != 0);
    assert(training.comm.staged == 1 && training.comm.outstanding == 1 && !training.comm.commits);
    assert(training.sharedJetty_.ReadCredit(3, training.memory, training.memory, 4) == 0);
    assert(training.comm.peer == 2 && training.comm.window == training.memory + 3);
    assert(training.comm.commits == 1 && training.comm.staged == 0 && training.comm.outstanding == 2);
    assert(training.comm.completions == 1);
    training.sharedJetty_.Submit();
    for (unsigned i = 0; i < 6; ++i) {
        training.WriteData(2, false);
    }
    assert(training.comm.peer == 1 && training.comm.outstanding == 8 && training.comm.drains == 0);
    training.WriteData(0, false);
    assert(training.comm.drains == 0 && training.comm.commits == 1 && training.comm.staged == 7);
    assert(training.sharedJetty_.ReadCredit(3, training.memory, training.memory, 4) == 0);
    assert(training.comm.commits == 2 && training.comm.staged == 0 && training.comm.outstanding == 10);
    assert(training.comm.completions == 2);
    training.sharedJetty_.Drain();
    training.sharedJetty_.Drain();
    assert(training.comm.commits == 2 && training.comm.drains == 1 && !training.comm.outstanding);
}

void TestBatchAndDrain()
{
    Training training;
    training.Init();
    constexpr unsigned limit = 16383;
    for (unsigned cycle = 1; cycle <= 2; ++cycle) {
        for (unsigned i = 1; i < limit; ++i) {
            training.WriteData(2, false);
            assert(training.comm.commits == (cycle - 1) * 2048 + i / 8 && training.comm.staged == i % 8);
            assert(training.comm.drains == cycle - 1 && training.comm.outstanding == i);
            assert(training.comm.lastSignaled == (i % 8 == 0));
        }
        training.WriteData(2, false);
        assert(training.comm.commits == cycle * 2048 && training.comm.completions == training.comm.commits);
        assert(training.comm.drains == cycle && !training.comm.outstanding && !training.comm.staged);
    }
    training.WriteData(2, true);
    training.sharedJetty_.Drain();
    assert(training.comm.commits == 4097 && training.comm.drains == 3 && !training.comm.outstanding);
}

void TestPartialBatchesAcrossPeers()
{
    Training training;
    training.Init();
    for (unsigned i = 0; i < 6; ++i) {
        training.WriteData(0, i == 5);
    }
    training.sharedJetty_.Submit();
    for (unsigned i = 0; i < 4; ++i) {
        training.WriteData(2, i == 3);
    }
    training.sharedJetty_.Submit();
    assert(training.comm.commits == 2 && training.comm.completions == 2 && training.comm.outstanding == 10 &&
           training.comm.drains == 0);
    for (unsigned i = 0; i < 22; ++i) {
        training.WriteData(3, false);
    }
    assert(training.comm.commits == 4 && training.comm.staged == 6 && training.comm.outstanding == 32);
    training.WriteData(3, true);
    assert(training.comm.commits == 4 && training.comm.drains == 0 && training.comm.staged == 7);
    training.sharedJetty_.Drain();
    assert(training.comm.commits == 5 && training.comm.completions == 5 && training.comm.drains == 1 &&
           !training.comm.outstanding);
}

struct Forward : Training {
    int numEntriesPerRank_ = 1;
    int numTokens_ = 2;
    int requestRows_ = 1;
    int aivId_ = 0;
    unsigned syncs = 0;
    bool finished = false;
    bool useSharedJetty_ = true;
    Forward()
    {
        comm.allowUnsignaledCommit = true;
    }
    template <bool IsEmbedding = false>
    void SendData(uint32_t peer, bool isLast)
    {
        GM_ADDR notify = memory + 256 + peer * UB_ALIGN;
        assert(sharedJetty_.WriteForwardData<IsEmbedding>(peer, memory, memory, 32, notify, 1, isLast) == 0);
    }
    void InitFlagsAndCounters() {}
    void CountAndSortPhase() {}
    void SendCountToPeers()
    {
        WriteData(0, true);
        assert(comm.lastSignaled);
    }
    void GatherRecvCounts()
    {
        assert(comm.drains == 1 && !comm.outstanding);
    }
    void ExchangeIndices()
    {
        SendData(2, true);
        sharedJetty_.Submit();
    }
    template <bool>
    void SyncAll()
    {
        ++syncs;
        assert(comm.drains == (syncs < 2 ? syncs : 2U) && !comm.outstanding);
    }
    void OwnerDedupCount()
    {
        assert(syncs == 2);
    }
    void OwnerDedupAggregateAndEmit()
    {
        assert(syncs == 3);
    }
    void ExpandRequests()
    {
        assert(comm.drains == 3 && !comm.outstanding);
    }
    template <bool>
    void ExchangeTokenWithLocalRead()
    {
        assert(syncs == 4);
        SendData<true>(3, true);
        sharedJetty_.Submit();
    }
    void WriteNumRecv()
    {
        assert(comm.drains == 3 && !comm.outstanding);
        finished = true;
    }
#include "forward.inc"
};

void TestJettyContract()
{
    Forward forward;
    ExpectEngramFailure([&] { forward.Process<false>(); }, "Engram shared Jetty not initialized: aiv=3");
    assert(!forward.syncs && !forward.comm.attempts);
    ExpectEngramFailure([&] { forward.sharedJetty_.Init(forward.pipe, forward.comm, nullptr, 3U); },
                        "Missing Engram shared Jetty context for AIV 3");
    forward.context.multiChannelHandles[3] = 0;
    ExpectEngramFailure([&] { forward.Init(); }, "Missing Engram shared Jetty for AIV 3");
    ExpectEngramFailure([&] { forward.sharedJetty_.CheckInitialized(); }, "not initialized");
    forward.context.multiChannelHandles[3] = 35;
    forward.Init();
    forward.comm.failures = 1;
    assert(forward.sharedJetty_.WriteForwardData<true>(0, forward.memory, forward.memory, 32, forward.memory, 1,
                                                       true) != 0);
    forward.sharedJetty_.Drain();
    assert(forward.comm.attempts == 1 && !forward.comm.commits && !forward.comm.drains);
    forward.SendData<true>(0, false);
    assert(!forward.comm.commits);
    forward.SendData<true>(0, true);
    forward.sharedJetty_.Drain();
    assert(forward.comm.commits == 1 && forward.comm.drains == 1);
}

void TestForwardFailure()
{
    Forward forward;
    forward.Init();
    forward.comm.commitStatus = -7;
    ExpectEngramFailure([&] { forward.Process<false>(); }, "BatchCommit failed: ret=-7, rank=1, aiv=3, queued=1");
    assert(!forward.syncs && !forward.finished && forward.comm.staged == 1 && forward.comm.drains == 0);
    forward.comm.commitStatus = 0;
    forward.comm.drainStatus = -8;
    ExpectEngramFailure([&] { forward.sharedJetty_.Drain(); },
                        "Drain failed: ret=-8, rank=1, aiv=3, queued=0, outstanding=1");
    assert(forward.comm.commits == 1 && forward.comm.outstanding == 1);
    forward.comm.drainStatus = 0;
    forward.sharedJetty_.Drain();
    assert(forward.comm.commits == 1 && forward.comm.drains == 1 && !forward.comm.outstanding);
}

void TestForwardWithoutExtraReads()
{
    Forward forward;
    forward.Init();
    forward.sharedJetty_.Drain();
    assert(!forward.comm.attempts && !forward.comm.drains);
    for (unsigned i = 0; i < 8; ++i) {
        forward.SendData(0, i == 7);
    }
    assert(forward.comm.commits == 1 && forward.comm.completions == 1 && forward.comm.lastSignaled);
    forward.SendData(2, true);
    forward.sharedJetty_.Submit();
    assert(forward.comm.commits == 2 && forward.comm.completions == 2 && !forward.comm.drains);
    forward.sharedJetty_.Drain();
    assert(!forward.comm.reads && forward.comm.drains == 1 && forward.comm.commits == 2);
    forward.SendData(2, false);
    assert(forward.sharedJetty_.ReadCredit(2, forward.memory, forward.memory, 4) == 0);
    forward.SendData(2, true);
    forward.sharedJetty_.Drain();
    assert(forward.comm.reads == 1 && forward.comm.completions == 4 && forward.comm.drains == 2);
}

void TestEmbeddingSubmitInterval()
{
    Forward forward;
    forward.Init();
    for (unsigned i = 1; i <= 15; ++i) {
        forward.SendData<true>(2, i == 15);
        assert(forward.comm.commits == i / 2 && forward.comm.staged == i % 2);
        assert(forward.comm.outstanding == i && !forward.comm.drains &&
               forward.comm.completions == (i == 15 ? 1U : 0U));
    }
    forward.sharedJetty_.Submit();
    assert(forward.comm.commits == 8 && !forward.comm.staged && forward.comm.outstanding == 15);
    forward.SendData<true>(3, false);
    assert(forward.sharedJetty_.ReadCredit(3, forward.memory, forward.memory, 4) == 0);
    forward.SendData<true>(3, false);
    assert(forward.comm.commits == 9 && forward.comm.staged == 1 && forward.comm.completions == 2);
    forward.SendData<true>(3, true);
    forward.sharedJetty_.Submit();
    assert(forward.comm.commits == 10 && !forward.comm.staged && !forward.comm.drains);
    forward.sharedJetty_.Drain();
    assert(forward.comm.drains == 1 && forward.comm.completions == 3 && !forward.comm.outstanding);
}

template <bool IsEmbedding>
void TestForwardSqLimit()
{
    Forward forward;
    forward.Init();
    constexpr unsigned dataLimit = HCOMM_SQ_MAX_PENDING / 2U;
    for (unsigned i = 1; i < dataLimit; ++i) {
        forward.SendData<IsEmbedding>(2, false);
    }
    assert(forward.comm.outstanding == dataLimit - 1U && !forward.comm.completions && !forward.comm.drains);
    forward.SendData<IsEmbedding>(2, false);
    assert(!forward.comm.outstanding && forward.comm.completions == 1 && forward.comm.drains == 1 &&
           !forward.comm.reads);
    assert(forward.comm.commits == (IsEmbedding ? 8192U : 2048U));
    forward.SendData<IsEmbedding>(2, true);
    forward.sharedJetty_.Drain();
    assert(!forward.comm.outstanding && forward.comm.completions == 2 && forward.comm.drains == 2 &&
           !forward.comm.reads);
}

struct Sender {
    static constexpr int PIPE_S = 1;
    static constexpr int PIPE_MTE3 = 2;
    AllToAllvConfig config_;
    uint32_t pipelinesPerRank_ = 1;
    uint32_t maxTokensPerSlot_ = 1;
    uint32_t tokenSlotSize_ = 32;
    uint32_t tokenDataOffset_ = 640;
    uint32_t tokenWriteOffset_ = 256;
    EngramGradSharedJetty* sharedJetty_;
    EngramGradSharedJetty::Comm* comm_;
    EngramCommContext* context_;
    TPipe* pipe_;
    uint32_t jobIndex_ = 3;
    Sender(Gradient& gradient, bool shared)
        : sharedJetty_(shared ? &gradient.sharedJetty_ : nullptr),
          comm_(&gradient.comm),
          context_(&gradient.context),
          pipe_(&gradient.pipe)
    {
        config_.rankId = gradient.context.rankId;
        config_.srcGM = gradient.memory;
        config_.rowBytes = 32;
    }
    void WaitSlotCredit(uint32_t, uint32_t, uint32_t, int32_t&)
    {
        assert(comm_->batchInits == (sharedJetty_ != nullptr ? 1U : 0U));
    }
    void RetireCreditCounter() {}
    uint64_t pendingHandles_[ALLTOALLV_MAX_PENDING]{};
    uint32_t pendingHandleCount_ = 0;
#include "send.inc"
};

void TestGradLazyInit(bool barrierFirst)
{
    Gradient gradient;
    Sender sender(gradient, true);
    gradient.sharedJetty_.Drain();
    assert(gradient.comm.batchInits == 0 && gradient.pipe.used == 0);
    if (barrierFirst) {
        gradient.sharedJetty_.InitIfNeeded(gradient.pipe, gradient.comm, &gradient.context, 3);
        gradient.Write(0);
        gradient.sharedJetty_.Drain();
    }
    sender.SendUnitRemote(2, 0, 2, 0);
    sender.SendUnitRemote(3, 0, 1, 2);
    assert(gradient.comm.batchInits == 1 && gradient.pipe.used == EngramGradSharedJetty::BATCH_BYTES);
    assert(gradient.comm.outstanding == 3 && gradient.comm.peer == 2);
    assert(gradient.sharedJetty_.ReadCredit(3, gradient.memory, gradient.memory, 4) == 0);
    gradient.sharedJetty_.Drain();
    assert(!gradient.comm.outstanding && gradient.comm.drains == (barrierFirst ? 2U : 1U));
}

void TestPendingHandleFailure()
{
    Gradient gradient;
    Sender sender(gradient, false);
    for (uint32_t i = 0; i < ALLTOALLV_MAX_PENDING; ++i) {
        sender.PushPendingHandle(i + 1);
    }
    gradient.comm.drainStatus = -9;
    ExpectEngramFailure([&] { sender.PushPendingHandle(1); }, "Drain failed, ret=-9, rankId=1, jobIdx=3");
    assert(gradient.comm.drains == 1 && sender.pendingHandleCount_ == ALLTOALLV_MAX_PENDING);
}

void TestRetryExhausted(bool shared)
{
    Gradient gradient;
    Sender sender(gradient, shared);
    gradient.comm.failures = ALLTOALLV_RETRY_COUNT + 1U;
    ExpectEngramFailure([&] { sender.SendUnitRemote(2, 0, 2, 0); },
                        "WriteWithNotifyNbi failed after 3 retries, ret=1, rankId=1, dstRank=2");
    assert(gradient.comm.attempts == gradient.comm.failures);
    assert(!gradient.comm.staged && !gradient.comm.outstanding && !gradient.comm.commits);
}

void TestRetry(bool shared)
{
    Gradient gradient;
    Sender sender(gradient, shared);
    if (shared) {
        gradient.Init();
    }
    gradient.comm.failures = 3;
    assert(sender.SendOneSlot(1, 2, 0, 0, 2, 0, 0) == 1);
    assert(gradient.comm.attempts == 4 && gradient.comm.staged == (shared ? 1U : 0U));
    assert(gradient.comm.completions == 0);
    assert(sender.SendOneSlot(1, 2, 0, 0, 2, 1, 1) == 1);
    if (shared) {
        assert(gradient.comm.staged == 2 && gradient.comm.outstanding == 2 && gradient.comm.completions == 1);
    }
    gradient.sharedJetty_.Drain();
    assert(gradient.comm.drains == (shared ? 1U : 0U));
}

struct FetchBuffers : Training {
    uint32_t numRanks_ = 8;
    uint32_t totalBlocks_ = 64;
    uint32_t numTokens_ = 1;
    uint32_t indicesBatchSize_ = 0;
    uint32_t sendChunkRows_ = 0;
    uint32_t stagingRingSlots_ = 2;
    uint32_t maxTokensPerSlot_ = 4096;
    uint32_t maxIndicesPerSlot_ = 64;
    uint64_t ubSize_ = 188416;
    bool useSharedJetty_ = true;
    TPipe* tpipe_ = &pipe;
    TBuf<> rankCountsBuf_;
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> partialCountsBuf_;
    TBuf<> creditBuf_;
    TBuf<> indicesBuf_;
    TBuf<> tokenIdxInRankBuf_;
    TBuf<> rankIDsBuf_;
    TBuf<> positionsBuf_;
    TBuf<> divisorBuf_;
    TBuf<> gatherTmpBuf_;
    TBuf<> maskBuf_;
    void InitHcommAndPipe()
    {
        pipe.used +=
            EngramWindow::FETCH_HCOMM_BYTES + EngramWindow::FETCH_RELAY_BUFFERS * EngramWindow::FETCH_TILE_BYTES;
        if (useSharedJetty_) {
            Init();
        }
    }
#include "forward_buffers.inc"
};

void TestFetchUb(bool shared)
{
    FetchBuffers buffers;
    buffers.useSharedJetty_ = shared;
    const uint64_t minimum = EngramWindow::PlanFetchUb(0, 8, 64, 1, shared, ENGRAM_SEND_CHUNK_ROWS).requiredBytes;
    assert(minimum == 69600U + (shared ? EngramTrainSharedJetty::BATCH_BYTES : 0U));
    for (uint32_t tokens : {0U, 1U, 65U}) {
        buffers.numTokens_ = tokens;
        buffers.ubSize_ = minimum - 1;
        ExpectEngramFailure([&] { buffers.InitUbBuffers(); }, "Engram train UB overflow");
        assert(!buffers.pipe.used && !buffers.comm.batchInits);
    }
    buffers.ubSize_ = minimum;
    buffers.InitUbBuffers();
    assert(buffers.indicesBatchSize_ == 1 && buffers.pipe.used == minimum);
    assert(buffers.sendChunkRows_ == 1 && buffers.maxTokensPerSlot_ == buffers.stagingRingSlots_);
    assert(buffers.rankIDsBuf_.bytes.size() == EngramWindow::FETCH_COMPARE_ALIGN &&
           buffers.maskBuf_.bytes.size() == 32);
    FetchBuffers large;
    large.useSharedJetty_ = shared;
    large.numRanks_ = 1024;
    ExpectEngramFailure([&] { large.InitUbBuffers(); }, "ranks=1024, blocks=64");
    assert(!large.pipe.used && !large.comm.batchInits);
    for (uint32_t tokens : {0U, 1U, 64U, 65U, 127U, 128U, 129U, 257U, 60000U}) {
        FetchBuffers normal;
        normal.useSharedJetty_ = shared;
        normal.numTokens_ = tokens;
        normal.InitUbBuffers();
        const auto plan = EngramWindow::PlanFetchUb(normal.ubSize_, 8, 64, tokens, shared, ENGRAM_SEND_CHUNK_ROWS);
        assert(normal.indicesBatchSize_ >= 1024U);
        assert(normal.sendChunkRows_ == ENGRAM_SEND_CHUNK_ROWS);
        assert(normal.maxTokensPerSlot_ == normal.stagingRingSlots_ * ENGRAM_SEND_CHUNK_ROWS);
        const uint32_t indexCount = std::max(normal.indicesBatchSize_, normal.sendChunkRows_);
        assert(normal.indicesBuf_.bytes.size() >= indexCount * sizeof(int32_t));
        assert(normal.tokenIdxInRankBuf_.bytes.size() == normal.indicesBuf_.bytes.size());
        assert(normal.pipe.used == plan.requiredBytes && normal.pipe.used <= normal.ubSize_);
        const auto compareBytes = normal.rankIDsBuf_.bytes.size();
        const auto compareCount = compareBytes / sizeof(int32_t);
        assert(compareCount >= normal.indicesBatchSize_);
        assert(compareBytes % EngramWindow::FETCH_COMPARE_ALIGN == 0 &&
               normal.maskBuf_.bytes.size() * 8 >= compareCount);
    }
}

struct GradBuffers {
    uint32_t rankId_ = 1;
    uint32_t totalBlocks_ = 64;
    uint32_t softBarrierPageInts_ = totalBlocks_ * STATE_OFFSET / sizeof(int32_t);
    uint32_t numRanks_;
    uint32_t aivId_ = 3;
    uint32_t unsortBatch_ = 0;
    uint32_t statusBufBytes_;
    uint32_t tempBufBytes_;
    uint32_t indicesBufBytes_;
    uint32_t indicesBufElements_;
    int64_t hiddenBytes_;
    uint64_t ubSize_ = 188416;
    bool useSharedJetty_ = true;
    bool dedup_ = false;
    TBuf<> runStartsBuf_;
    Gradient gradient;
    TPipe* tpipe_ = &gradient.pipe;
    EngramCommContext* ctxPtr_ = &gradient.context;
    EngramGradSharedJetty::Comm& hcomm_ = gradient.comm;
    TBuf<> hcommBuf_;
    TBuf<> statusBuf_;
    TBuf<> tempBuf_;
    TBuf<> indicesBuf_;
    TBuf<> entryBuf_;
    TBuf<> gradBuf_;
    static uint64_t Ceil(uint64_t numerator, uint64_t denominator)
    {
        return (numerator + denominator - 1) / denominator;
    }
    void CalcFullRowBufferBytes() {}
    void AssertScatterBufferCapacity() {}
#include "allocation.inc"
};

void TestExchangeUb(uint32_t ranks, int64_t rowBytes, uint32_t expectedBatch, bool shared, bool dedup = false)
{
    GradBuffers grad;
    grad.useSharedJetty_ = shared;
    grad.numRanks_ = ranks;
    grad.hiddenBytes_ = rowBytes;
    grad.dedup_ = dedup;
    grad.InitBuffers();
    assert(grad.gradient.comm.batchInits == 0);
    if (shared) {
        grad.gradient.Init();
    }
    const auto plan = PlanGradExchangeUb(ranks, grad.totalBlocks_, rowBytes, shared, dedup);
    assert(grad.runStartsBuf_.bytes.size() == (dedup ? ENTRY_BATCH_CAP * sizeof(int32_t) : 0U));
    assert(grad.gradient.pipe.used == plan.requiredBytes);
    assert(grad.gradient.pipe.used <= grad.ubSize_);
    assert(grad.unsortBatch_ == expectedBatch);
    assert(grad.tempBuf_.bytes.size() >= expectedBatch * sizeof(int64_t));
    assert(grad.tempBuf_.bytes.size() >= grad.softBarrierPageInts_ * sizeof(int32_t));

    GradBuffers exact;
    exact.useSharedJetty_ = shared;
    exact.numRanks_ = ranks;
    exact.hiddenBytes_ = rowBytes;
    exact.dedup_ = dedup;
    exact.ubSize_ = plan.requiredBytes;
    exact.InitBuffers();
    if (shared) {
        exact.gradient.Init();
    }
    assert(exact.gradient.pipe.used == exact.ubSize_);

    GradBuffers tight;
    tight.useSharedJetty_ = shared;
    tight.numRanks_ = ranks;
    tight.hiddenBytes_ = rowBytes;
    tight.dedup_ = dedup;
    tight.ubSize_ = grad.gradient.pipe.used - 1;
    try {
        tight.InitBuffers();
        assert(false && "overflow must be caught before allocation");
    } catch (const DeviceTrap&) {
        assert(tight.gradient.pipe.used == 0);
    }
}

int main()
{
    TestCredits();
    TestBatchAndDrain();
    TestPartialBatchesAcrossPeers();
    TestJettyContract();
    TestForwardFailure();
    TestForwardWithoutExtraReads();
    TestEmbeddingSubmitInterval();
    TestForwardSqLimit<false>();
    TestForwardSqLimit<true>();
    TestGradLazyInit(false);
    TestGradLazyInit(true);
    TestPendingHandleFailure();
    Forward forward;
    forward.Init();
    forward.Process<false>();
    assert(forward.finished && !forward.comm.reads && forward.comm.completions == 3);
    for (bool shared : {true, false}) {
        TestFetchUb(shared);
        TestRetryExhausted(shared);
        TestRetry(shared);
        TestExchangeUb(8, 1024, 64, shared, true);
        TestExchangeUb(194, 2, 0, shared);
        TestExchangeUb(247, 32, 2048, shared);
        TestExchangeUb(8, TILE_BYTES, 1, shared);
        TestExchangeUb(8, TILE_BYTES + UB_ALIGN, 0, shared);
    }
    assert(initStage == InitStage::IDLE);
}
