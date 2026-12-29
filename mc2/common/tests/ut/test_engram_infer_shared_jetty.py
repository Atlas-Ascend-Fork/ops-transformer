# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


STUB = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "moe_engram_checks.h"
#include "moe_engram_comm_context.h"
using namespace Mc2Kernel;
#define ASCEND_IS_AIV (true)
#define ascendc_assert(...) ((void)0)
namespace AscendC {
using MultiChannelHandle = uint64_t;
using ChannelHandle = uint64_t;
struct UrmaWqeEntry { int odr, fence, se, cqe, inlineEn; };
template<class T> struct LocalTensor {
    T* data;
    T operator()(size_t i) { return data[i]; }
    T GetValue(size_t i) { return data[i]; }
    void SetValue(size_t i, T value) { data[i] = value; }
};
uint32_t blocks = 2;
uint32_t GetBlockNum() { return blocks; }
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
uint32_t flushes = 0;
uint32_t bypassReads = 0;
template<class T> struct GlobalTensor {
    T* ptr = nullptr;
    T pending = 0;
    void SetGlobalBuffer(T* addr, size_t size) { assert(addr && size == 1); ptr = addr; }
    void SetValue(size_t index, T value) { assert(index == 0); pending = value; }
};
template<class T, CacheLine, DcciDst> void DataCacheCleanAndInvalid(GlobalTensor<T>& tensor) {
    *tensor.ptr = tensor.pending;
    ++flushes;
}
int32_t ReadGmBypassDCache(int32_t* addr) {
    ++bypassReads;
    return *addr;
}
}
struct Buffer {
    void* ptr = nullptr;
    template<class T> AscendC::LocalTensor<T> Get() { assert(ptr); return {static_cast<T*>(ptr)}; }
};
struct Batch { uint64_t channelHandle; bool bound = false; };
struct Hcomm {
    std::vector<uint32_t> peers;
    std::vector<uint64_t> drained;
    std::vector<size_t> signaled;
    uint32_t staged = 0, commits = 0, completions = 0;
    int readStatus = 0;
    int commitStatus = 0;
    int drainStatus = 0;
    Batch MakeBatchHandle(uint64_t h, AscendC::LocalTensor<uint8_t>, uint32_t, GM_ADDR base = nullptr) { return {h, base != nullptr}; }
    Batch& GetHandleRef(Batch& b, uint32_t peer, GM_ADDR base) {
        b.bound = true;
        if (base) peers.push_back(peer);
        else assert(peer == 0);
        return b;
    }
    template<auto const& cfg> int ReadNbi(Batch& b, GM_ADDR dst, GM_ADDR src, uint32_t bytes) {
        static_assert(cfg.odr == (cfg.cqe ? 6 : 5), "Only completion reads require strong ordering");
        assert(b.bound && b.channelHandle && bytes == 1 && cfg.fence);
        if (readStatus) return readStatus;
        assert(++staged <= 16);
        completions += cfg.cqe;
        if (cfg.cqe) signaled.push_back(peers.size());
        *dst = *src;
        return 0;
    }
    int BatchCommit(Batch&) {
        assert(staged);
        if (commitStatus) return commitStatus;
        staged = 0;
        ++commits;
        return 0;
    }
    int Drain(uint64_t h) {
        assert(!staged);
        if (drainStatus) return drainStatus;
        drained.push_back(h);
        return 0;
    }
    uint32_t batchDrains = 0;
    int Drain(Batch& b) { assert(b.bound); ++batchDrains; return Drain(b.channelHandle); }
};
namespace Mc2Kernel { constexpr uint32_t ENGRAM_BATCH_BUFFER_BYTES = 1024; }
constexpr uint32_t ENGRAM_BATCH_CAPACITY = 16;
bool IsValidEntry(int32_t i, int64_t n) { return i >= 0 && i < n; }
struct Harness {
    Hcomm hcomm_;
    Batch sharedBatch_{11}, activeBatchHandle_{};
    uint32_t preparedReadCount_=0, sharedPending_=0, peerIndex_=0, numRanks_=3, rankId_=1, aivId_=0;
    uint32_t totalBlocks_=1, channelsPerRank_=1, hiddenBytes_=1, numEntriesPerRank_=1;
    bool sharedInfer_=true;
    EngramCommContext* ctxPtr_=nullptr;
    GM_ADDR workspaceGM_, fetchedGM_;
    Buffer commBufferBuf_, hcommHandleBuf_, rankCountsBuf_, rankOffsetsBuf_, rankReadCntBuf_, hcommBatchBuf_;
    Buffer tokenIdxInRankBuf_, indicesBuf_;
"""

CASES = r"""
};
void CheckReadFailure(bool shared) {
    Harness fetch;
    fetch.sharedInfer_ = shared;
    uint8_t scratch = 0;
    fetch.hcommBatchBuf_ = {&scratch};
    uint32_t pending = HCOMM_SQ_MAX_PENDING - 1U;
    auto issue = [&] { fetch.IssueRemoteRow(7, &scratch, &scratch, &scratch, 1, true, pending); };
    fetch.hcomm_.readStatus = -6;
    AscendC::ExpectEngramFailure(issue, "ReadNbi failed: ret=-6");
    assert(!fetch.preparedReadCount_ && !fetch.hcomm_.staged && pending == HCOMM_SQ_MAX_PENDING - 1U);
    fetch.hcomm_.readStatus = 0;
    fetch.hcomm_.commitStatus = -7;
    AscendC::ExpectEngramFailure(issue, "BatchCommit failed: ret=-7");
    assert(fetch.preparedReadCount_ == 1 && fetch.hcomm_.staged == 1 && !fetch.hcomm_.commits);
    assert(fetch.hcomm_.drained.empty() && !fetch.hcomm_.batchDrains);
    fetch.hcomm_.commitStatus = 0;
    fetch.FlushPreparedReads();
    assert(!fetch.preparedReadCount_ && fetch.hcomm_.commits == 1);
    pending = HCOMM_SQ_MAX_PENDING - 1U;
    fetch.hcomm_.drainStatus = -8;
    AscendC::ExpectEngramFailure(issue, "Drain failed: ret=-8");
    assert(pending == HCOMM_SQ_MAX_PENDING && fetch.hcomm_.drained.empty());

    EngramCommContext ctx{};
    ctx.multiChannelHandles[0] = 11;
    ctx.hcommHandle[0] = 7;
    fetch.ctxPtr_ = &ctx;
    fetch.channelsPerRank_ = shared ? ENGRAM_INFER_SHARED_JETTY_FLAG | 1U : 1U;
    ctx.channelsPerRank = fetch.channelsPerRank_;
    AscendC::ExpectEngramFailure([&] { fetch.Process(); }, "Drain failed");
    assert(fetch.hcomm_.drained.empty());
}
void CheckWait(uint32_t fetchBlocks, uint32_t waitBlocks, uint32_t rank, bool hasState=true) {
    constexpr uint32_t pool=64, ranks=8;
    EngramCommContext ctx{};
    int32_t published=0;
    if (hasState) {
        ctx.hcommHandle[Host::ENGRAM_FETCH_BLOCK_COUNT_SLOT]=reinterpret_cast<uint64_t>(&published);
    }
    ctx.channelsPerRank=2U;
    assert(GetDirectFetchBlockCountPtr(&ctx)==nullptr);
    ctx.channelsPerRank=ENGRAM_INFER_SHARED_JETTY_FLAG | pool;
    AscendC::flushes=0;
    AscendC::bypassReads=0;
    if (fetchBlocks) {
        PublishDirectFetchBlockCount(&ctx, fetchBlocks==16 ? 64 : 16);
        PublishDirectFetchBlockCount(&ctx, fetchBlocks);
    }
    assert(AscendC::flushes==(hasState && fetchBlocks ? 2U : 0U));
    assert(published==static_cast<int32_t>(hasState ? fetchBlocks : 0U));
    bool expected[pool]{};
    for (uint32_t i=0; i<pool; ++i) {
        ctx.multiChannelHandles[i]=100+i;
        if (!hasState || !fetchBlocks) expected[i]=true;
        else if (fetchBlocks>=ranks) {
            expected[i]=i<fetchBlocks && GetCoreAssignment(fetchBlocks,i,ranks,rank,3).assignedRank!=rank;
        }
    }
    if (hasState && fetchBlocks && fetchBlocks<ranks) {
        for (uint32_t owner=0; owner<ranks; ++owner) {
            if (owner!=rank) expected[owner%fetchBlocks]=true;
        }
    }
    Harness wait;
    uint8_t scratch=0;
    wait.ctxPtr_=&ctx;
    wait.channelsPerRank_=ctx.channelsPerRank;
    wait.numRanks_=ranks;
    wait.rankId_=rank;
    wait.hcommBatchBuf_={&scratch};
    AscendC::blocks=waitBlocks;
    for (wait.aivId_=0; wait.aivId_<waitBlocks; ++wait.aivId_) wait.Process();
    assert(AscendC::bypassReads==(hasState ? waitBlocks : 0U));
    assert(wait.hcomm_.peers.empty() && !wait.hcomm_.staged && !wait.hcomm_.commits);
    assert(wait.hcomm_.batchDrains==wait.hcomm_.drained.size());
    for (auto handle:wait.hcomm_.drained) {
        assert(handle>=100 && handle<100+pool && expected[handle-100]);
        expected[handle-100]=false;
    }
    for (bool missing:expected) assert(!missing);
    if (hasState && fetchBlocks==64) assert(wait.hcomm_.batchDrains==21);
    if (hasState && fetchBlocks==16) assert(wait.hcomm_.batchDrains==14);
}
int main() {
    CheckReadFailure(false);
    CheckReadFailure(true);
    for (uint32_t rank=0;rank<8;++rank) {
        for (uint32_t fetch=1;fetch<=64;++fetch) {
            for (uint32_t wait:{1U,4U,16U,64U}) CheckWait(fetch,wait,rank);
        }
    }
    CheckWait(0,16,0);
    CheckWait(64,16,0,false);
    AscendC::blocks=2;
    Harness f;
    constexpr uint32_t first = 1026, total = 32767 + 2;
    uint8_t tables[] = {10,11,12}, out[total]{}, scratch = 0;
    uint64_t bases[] = {uint64_t(tables),0,uint64_t(tables+2)};
    uint32_t counts[] = {first,0,total-first}, offsets[] = {0,0,first}, positions[total];
    int32_t indices[total];
    for (uint32_t i=0; i<total; ++i) { positions[i]=i; indices[i]=i<first ? 0 : 2; }
    indices[total-1] = -1;
    f.workspaceGM_=&scratch;
    f.fetchedGM_=out;
    f.commBufferBuf_={bases};
    f.rankCountsBuf_={counts};
    f.rankOffsetsBuf_={offsets};
    f.indicesBuf_={indices};
    f.tokenIdxInRankBuf_={positions};
    f.RemoteFetchRank(0,0,0,1);
    assert(f.sharedPending_==first && !f.hcomm_.staged && f.hcomm_.completions==1);
    assert(f.hcomm_.drained.empty());
    f.RemoteFetchRank(2,0,0,1);
    assert(f.sharedPending_==2 && !f.hcomm_.staged && f.hcomm_.completions==3);
    assert(f.hcomm_.drained==std::vector<uint64_t>{11});
    assert((f.hcomm_.signaled==std::vector<size_t>{first,32767,total}));
    assert(f.hcomm_.peers.size()==total && f.hcomm_.peers[first-1]==0 && f.hcomm_.peers[first]==1);
    assert(out[first-1]==10 && out[first]==12 && out[total-2]==12 && out[total-1]==0 && scratch==12);

    EngramCommContext context{};
    for (unsigned i=0; i<5; ++i) context.multiChannelHandles[i]=11+i;
    Harness wait;
    wait.ctxPtr_=&context;
    wait.channelsPerRank_=ENGRAM_INFER_SHARED_JETTY_FLAG | 5;
    context.channelsPerRank=wait.channelsPerRank_;
    wait.hcommBatchBuf_={&scratch};
    for (wait.aivId_=0; wait.aivId_<2; ++wait.aivId_) wait.Process();
    assert((wait.hcomm_.drained==std::vector<uint64_t>{11,13,15,12,14}));

    f.sharedInfer_=false;
    f.hcommBatchBuf_={&scratch};
    f.channelsPerRank_=2;
    uint64_t handles[]={7,8,0,0,9,10};
    uint32_t pending[]={0,0,0};
    f.hcommHandleBuf_={handles};
    f.rankReadCntBuf_={pending};
    f.RemoteFetchRank(0,0,1,2);
    assert(pending[0]==first/2 && !f.hcomm_.staged && f.hcomm_.peers.size()==total);
}
"""


class DirectInferenceTest(unittest.TestCase):
    def test_pool_read_wait_and_legacy(self):
        mc2 = Path(__file__).resolve().parents[3]
        fetch = (
            mc2 / "engram_fetch/op_kernel/arch35/engram_fetch_arch35.h"
        ).read_text()
        wait = (
            mc2 / "engram_fetch_wait/op_kernel/arch35/engram_fetch_wait_arch35.h"
        ).read_text()
        utils = (mc2 / "engram_fetch/op_kernel/engram_fetch_utils.h").read_text()
        host = (mc2 / "common/torch_extension/csrc/elastic_buffer.cpp").read_text()
        slot = next(
            line
            for line in host.splitlines()
            if line.startswith("constexpr uint32_t ENGRAM_FETCH_BLOCK_COUNT_SLOT =")
        )
        config_start = utils.index("constexpr AscendC::UrmaWqeEntry URMA_UNORDERED_CFG")
        config = f"namespace Host {{ {slot} }}\n"
        config += "static_assert(Host::ENGRAM_FETCH_BLOCK_COUNT_SLOT == ENGRAM_FETCH_BLOCK_COUNT_SLOT);\n"
        config += utils[config_start : utils.index("#endif", config_start)]
        limit = utils.index("constexpr uint32_t MAX_CHANNELS_PER_RANK")
        config += utils[limit : utils.index(";", limit) + 1] + "\n"
        config += utils[
            utils.index("struct CoreAssignment") : utils.index(
                "template <AscendC::HardEvent"
            )
        ]
        reads = fetch[
            fetch.index("template <auto const& config>\n__aicore__") : fetch.index(
                "EngramFetchArch35::FetchByRank"
            )
        ]
        reads = reads[: reads.rindex("__aicore__")].replace("EngramFetchArch35::", "")
        process = wait[
            wait.index("__aicore__ inline void EngramFetchWaitArch35::Process") :
        ]
        code = reads + process.split("#endif")[0].replace("EngramFetchWaitArch35::", "")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "infer"
            shutil.copyfile(
                Path(__file__).parent / "engram/engram_kernel_operator_stub.h",
                Path(tmp) / "kernel_operator.h",
            )
            subprocess.run(
                [
                    shutil.which("c++") or "g++",
                    "-std=c++17",
                    "-I",
                    tmp,
                    "-I",
                    str(mc2 / "common/moe/op_kernel"),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(binary),
                ],
                input=STUB.replace("struct Harness {", config + "struct Harness {")
                + code
                + CASES,
                text=True,
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
