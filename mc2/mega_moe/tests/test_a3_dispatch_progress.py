#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression of production A3 dispatch and cross-core credit methods.

Only device memory copies and signal transport are mocked. Method bodies are
extracted from the current kernel so protocol edits are exercised by these tests.
Run with python tests/test_a3_dispatch_progress.py from mega_moe.
"""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "op_kernel/arch22/mega_moe_kernel_a3.hpp"


def method(source, name):
    match = re.search(
        r"^\s+(?:CATLASS_DEVICE\s+)?(?:void|bool|uint32_t)\s+" + name + r"\(",
        source,
        re.M,
    )
    if match is None:
        raise ValueError(f"Kernel method not found: {name}")
    start = match.start()
    brace = source.index("{", match.end())
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end].replace("CATLASS_DEVICE", "")


HARNESS = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#define CATLASS_DEVICE
#define __gm__
constexpr int PIPE_FIX = 1, PIPE_MTE3 = 2;
constexpr uint16_t SYNCFLAGC2V = 1, SYNCFLAGV2C = 2, SYNCFLAG_SHARED_GMM1_C2V = 11;
template<class A, class B> auto min(A a, B b) { return std::min<std::common_type_t<A, B>>(a, b); }

struct SignalBus {
    std::mutex mutex;
    std::condition_variable cv;
    uint32_t ready = 0, credit = 0, published = 0, returns = 0, waits = 0, phaseDone = 0;
    bool blocked = false;

    void Set(uint16_t flag) {
        std::lock_guard<std::mutex> lock(mutex);
        if (flag == SYNCFLAGC2V) { ++ready; ++published; }
        else if (flag == SYNCFLAG_SHARED_GMM1_C2V) { ++credit; ++returns; }
        else { assert(flag == SYNCFLAGV2C); ++phaseDone; }
        cv.notify_all();
    }
    void Wait(uint16_t flag) {
        std::unique_lock<std::mutex> lock(mutex);
        auto& count = flag == SYNCFLAGC2V ? ready : credit;
        if (flag == SYNCFLAG_SHARED_GMM1_C2V) {
            ++waits;
            if (count == 0) { blocked = true; cv.notify_all(); }
        }
        const bool arrived = cv.wait_for(lock, std::chrono::seconds(3), [&] { return count > 0; });
        assert(arrived && "Unexpected wait: missing ready or stale/missing credit");
        --count;
    }
};
SignalBus bus;
namespace AscendC {
struct int4b_t {};
enum class HardEvent { MTE3_S };
template<class T> struct GlobalTensor {};
template<int Mode> void CrossCoreWaitFlag(uint16_t flag) { bus.Wait(flag); }
template<int Mode, int Pipe> void CrossCoreSetFlag(uint16_t flag) { bus.Set(flag); }
template<bool Hard> void SyncAll() {}
uint32_t ReadGmBypassDCache(uint32_t* value) { return *value; }
}
template<AscendC::HardEvent Event> void SyncEvent() {}
void gm_dcci(uint32_t*) {}
@POLICY@
struct Shape {
    uint32_t rows = 512;
    uint32_t m() const { return rows; }
    uint32_t k() const { return 4; }
};
struct Params {
    uint32_t EP = 2, expertPerRank = 4, dispatchProducerCount = 3, epilogueGranularity = 2;
    uint32_t sharedExpertNum = 0, gmm1InputExpertSlotWidth = 8;
    uint64_t maxOutputSize = 1000;
    Shape problemShape;
};
struct Table {
    std::vector<uint32_t> data;
    uint32_t GetValue(size_t index) const { return data.at(index); }
};
struct BlockMmad {
    struct DispatchPolicy { static constexpr bool ASYNC = true; };
    uint32_t synchronized = 0;
    void SynchronizeBlock() { ++synchronized; }
};
template<bool Compact = false> struct KernelHarness {
    static constexpr bool BatchedDispatch = true, DedupOn_ = false, COMPACT_INDEX_ROUTING = Compact;
    using ElementB = int8_t;
    static constexpr uint32_t ACTIVATION_CREDIT_BATCH = @CREDIT_BATCH@;
    static constexpr uint16_t ACTIVATION_CREDIT_FLAG = SYNCFLAG_SHARED_GMM1_C2V;
    uint32_t coreIdx = 0, coreNum = 3, expertPerRankAligned = 4, nSyncSwiglu = 0;
    Table cumsumMM, ubTokenPerExpertCache, ubPreSumBeforeRankCache;
    std::vector<uint32_t> dequantSum = std::vector<uint32_t>(8);
    std::array<uint32_t, 384> progress{};
    struct { uint8_t* ptrDispatchProgress; } workspaceInfo{reinterpret_cast<uint8_t*>(progress.data())};
    std::array<bool, 2> masked{};
    std::array<std::vector<std::array<int8_t, 4>>, 2> remote;
    std::array<std::vector<float>, 2> remoteScale;
    std::vector<std::array<int8_t, 4>> input;
    std::vector<float> scale;
    std::vector<int8_t> physicalInput;
    std::vector<uint32_t> copies, consumedRows;
    uint32_t compactCopies = 0;
    bool IsRankMasked(uint32_t peer) const { return masked.at(peer); }
    // Only needed for parsing the discarded W4A8 branch of this W8A8 harness.
    template<bool Batched> bool IsActivationBoundary(const Params&, uint32_t) { return false; }


    void CopyCompactIndexRows(const Params& params, uint32_t peer, uint32_t group, uint32_t rows,
                              uint64_t row, uint64_t dst, int32_t& pingpong) {
        assert(Compact && "Ordinary dispatch entered the compact copy path");
        ++compactCopies;
        uint64_t groupBase = 0;
        for (uint32_t g = 0; g < group; ++g)
            groupBase += cumsumMM.GetValue((params.EP - 1) * params.expertPerRank + g);
        const auto inGroup = static_cast<uint32_t>(row - groupBase);
        assert(dst == groupBase * params.gmm1InputExpertSlotWidth + inGroup * params.problemShape.k());
        const uint64_t src = ubPreSumBeforeRankCache.GetValue(peer * params.expertPerRank + group);
        CopyDispatchedExpertRows(params, peer, row, groupBase, inGroup, src, rows, pingpong);
    }

    // Substitute only the DMA boundary: use the kernel's computed peer, source,
    // destination, count and expert offset to copy exact row and scale payloads.
    void CopyDispatchedExpertRows(const Params&, uint32_t peer, uint64_t row, uint64_t groupBase,
                                  uint32_t inGroup, uint64_t src, uint32_t rows, int32_t&) {
        for (uint32_t i = 0; i < rows; ++i) {
            input.at(row + i) = remote.at(peer).at(src + i);
            const auto& payload = remote.at(peer).at(src + i);
            const uint64_t dst = groupBase * 8 + (inGroup + i) * 4;
            std::copy(payload.begin(), payload.end(), physicalInput.begin() + dst);
            scale.at(row + i) = remoteScale.at(peer).at(src + i);
            ++copies.at(row + i);
        }
    }
    template<class Epilogue>
    void RunNonW4A8ActivationPass(const Params&, uint32_t rows, uint32_t start,
                                 uint32_t, Epilogue&) {
        assert(start == std::accumulate(consumedRows.begin(), consumedRows.end(), 0U));
        consumedRows.push_back(rows);
    }
@METHODS@
    void Drain(uint32_t issued, uint32_t acknowledged) {
@DRAIN@
    }
};

using Harness = KernelHarness<>;

template<bool Compact> void dispatchRounds() {
    KernelHarness<Compact> test;
    Params params;
    assert(test.UseRowActivation(params) == !Compact);
    // Highly skewed, one empty expert in the middle and an empty tail expert.
    const std::array<std::array<uint32_t, 8>, 2> rounds{{
        {{260, 0, 5, 0, 3, 0, 70, 0}},
        {{0, 0, 2, 0, 7, 0, 0, 0}}
    }};
    for (uint32_t round = 0; round < rounds.size(); ++round) {
        const auto& counts = rounds[round];
        test.ubTokenPerExpertCache.data.assign(counts.begin(), counts.end());
        test.cumsumMM.data.assign(8, 0);
        test.ubPreSumBeforeRankCache.data.assign(8, 0);
        for (uint32_t peer = 0; peer < 2; ++peer) {
            uint32_t src = 0;
            test.remote[peer].clear();
            test.remoteScale[peer].clear();
            for (uint32_t group = 0; group < 4; ++group) {
                test.cumsumMM.data[peer * 4 + group] = counts[peer * 4 + group] +
                    (peer ? counts[group] : 0);
                test.ubPreSumBeforeRankCache.data[peer * 4 + group] = src;
                for (uint32_t i = 0; i < counts[peer * 4 + group]; ++i, ++src) {
                    const int8_t tag = static_cast<int8_t>((round * 31 + peer * 11 + src) % 100);
                    test.remote[peer].push_back({tag, static_cast<int8_t>(group), static_cast<int8_t>(i % 100), -3});
                    test.remoteScale[peer].push_back(1.0F + src * 0.25F + peer * 200 + round * 400);
                }
            }
        }
        // Repeat the first round with a receive-budget boundary as well.
        for (uint32_t budget : {330U, 1000U}) {
            params.maxOutputSize = budget;
            test.input.assign(budget, {-99, -99, -99, -99});
            test.scale.assign(budget, -99);
            test.physicalInput.assign(budget * 8, -99);
            test.copies.assign(budget, 0);
            std::array<uint32_t, 2> dequant{};
            for (test.coreIdx = 0; test.coreIdx < params.dispatchProducerCount; ++test.coreIdx) {
                test.StoreDispatchProgress(0);
                assert(*test.DispatchProgressSlot(test.coreIdx) == 0);
                uint32_t first = 0, tail = 0;
                int32_t pingpong = 0;
                test.DispatchBatchedRecvExperts(params, first, tail, pingpong);
                dequant = {first, tail};
                const uint32_t last = test.coreIdx == 2 ? 6 : 7 + test.coreIdx;
                assert(*test.DispatchProgressSlot(test.coreIdx) == last);
            }
            uint32_t row = 0;
            for (uint32_t group = 0; group < 4; ++group) {
                const uint32_t groupStart = row;
                test.WaitDispatchExpert(params, group);
                for (uint32_t peer = 0; peer < 2; ++peer) {
                    // Independent expected stream: expert-major, then source-rank.
                    uint32_t src = 0;
                    for (uint32_t g = 0; g < group; ++g) src += counts[peer * 4 + g];
                    for (uint32_t i = 0; i < counts[peer * 4 + group]; ++i, ++row) {
                        if (row >= budget) continue;
                        assert(test.input[row] == test.remote[peer][src + i]);
                        const uint64_t dst = groupStart * 8 + (row - groupStart) * 4;
                        assert(std::equal(test.remote[peer][src + i].begin(), test.remote[peer][src + i].end(),
                                          test.physicalInput.begin() + dst));
                        assert(test.scale[row] == test.remoteScale[peer][src + i]);
                        assert(test.copies[row] == 1);
                    }
                }
            }
            const uint32_t expected = std::min(row, budget);
            assert(dequant[0] == std::min(counts[0] + counts[4], budget));
            assert(dequant[0] + dequant[1] == expected);
            assert(std::count(test.copies.begin(), test.copies.end(), 1) == expected);
        }
    }
    assert((test.compactCopies > 0) == Compact);
    // Masked and fully clipped peers still complete each producer wave.
    test.masked[1] = true;
    params.maxOutputSize = 0;
    for (test.coreIdx = 0; test.coreIdx < 3; ++test.coreIdx) {
        test.StoreDispatchProgress(0);
        uint32_t first = 0, tail = 0;
        int32_t pingpong = 0;
        test.DispatchBatchedRecvExperts(params, first, tail, pingpong);
        assert(first == 0 && tail == 0);
    }
    for (uint32_t group = 0; group < 4; ++group) test.WaitDispatchExpert(params, group);
}

void creditRounds() {
    Harness producer, consumer;
    Params params;
    BlockMmad block;
    for (uint32_t round = 0; round < 2; ++round) {
        consumer.consumedRows.clear();
        const uint32_t segments = round == 0 ? 9 : 3;
        auto produce = [&] {
            uint32_t issued = 0, acknowledged = 0;
            for (uint32_t i = 0; i < segments; ++i)
                producer.PublishGmm1Rows(block, issued, acknowledged);
            producer.Drain(issued, acknowledged);
        };
        auto consume = [&] {
            int epilogue = 0;
            consumer.ActivateRowSegments(params, epilogue, round == 0 ? 768U : 0U,
                                          round == 0 ? 1536U : 768U);
        };
        std::thread aic(produce);
        if (round == 0) {
            std::unique_lock<std::mutex> lock(bus.mutex);
            assert(bus.cv.wait_for(lock, std::chrono::seconds(3), [] { return bus.blocked; }));
            assert(bus.published == 8 && bus.returns == 0 && bus.ready == 8);
        }
        std::thread aiv(consume);
        aic.join();
        aiv.join();
        assert(consumer.consumedRows.size() == segments);
        assert(bus.credit == 0 && bus.ready == 0);
        assert(bus.returns == 2 && bus.waits == 2); // Short round neither returns nor waits for credit.
        assert(bus.phaseDone == (round + 1) * 2);
    }
    assert(bus.published == 12 && block.synchronized == 12);
}

void selector() {
    using MegaMoeConfig::Platform;
    for (const auto platform : {Platform::A2, Platform::A3}) {
        // The hidden 4096 shape is admitted on both platforms at EP8, and on Atlas A2 at EP16 as well.
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 4096, 2048, 512, 10, 8, true));
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 4096, 2048, 512, 10, 16, true) ==
               (platform == Platform::A2));
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 2048, 1024, 256, 8, 2, true));
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 2560, 1280, 512, 10, 8, true));
        assert(!MegaMoeConfig::SupportsBatchedDispatch(platform, 4096, 2048, 512, 10, 8, false));
        assert(!MegaMoeConfig::SupportsBatchedDispatch(platform, 4096, 2048, 512, 10, 4, true));
        // The hidden 6144 shape is an Atlas A2 shape, at EP8 and at EP16 alike.
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 6144, 6144, 128, 4, 8, true) ==
               (platform == Platform::A2));
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 6144, 6144, 128, 4, 16, true) ==
               (platform == Platform::A2));
        // The hidden 4096 shape is an Atlas A2 shape.
        assert(MegaMoeConfig::SupportsBatchedDispatch(platform, 4096, 4096, 256, 6, 8, true) ==
               (platform == Platform::A2));
    }
}

int main(int argc, char** argv) {
    assert(argc == 2);
    if (std::string(argv[1]) == "dispatch") dispatchRounds<false>();
    else if (std::string(argv[1]) == "compact") dispatchRounds<true>();
    else if (std::string(argv[1]) == "credit") creditRounds();
    else { assert(std::string(argv[1]) == "selector"); selector(); }
    std::cout << argv[1] << " regression passed\n";
}
"""


class A3DispatchRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = KERNEL.read_text(encoding="utf-8")
        names = (
            "ActivationRows",
            "UseRowActivation",
            "PublishGmm1Rows",
            "DispatchProgressSlot",
            "StoreDispatchProgress",
            "WaitDispatchExpert",
            "DispatchPeerRows",
            "DispatchBatchedRecvExperts",
            "ActivateRowSegments",
        )
        # DispatchProgressSlot returns an attributed pointer, not a scalar.
        slot_start = source.index(
            "    CATLASS_DEVICE __gm__ uint32_t* DispatchProgressSlot"
        )
        slot_end = source.index("\n    }", slot_start) + len("\n    }")
        bodies = []
        for name in names:
            body = (
                source[slot_start:slot_end]
                if name == "DispatchProgressSlot"
                else method(source, name)
            )
            if name == "ActivateRowSegments":
                body = "template<class ActivationEpilogue>\n" + body
            bodies.append(body)
        run_gmm = method(source, "RunGmm1Experts")
        drain = run_gmm[
            run_gmm.rindex("        while (issued - acknowledged") : run_gmm.rindex("}")
        ]
        batch = re.search(r"ACTIVATION_CREDIT_BATCH\s*=\s*(\d+)", source).group(1)
        policy = (ROOT / "op_kernel/arch22/mega_moe_tiling_a2a3.h").read_text(
            encoding="utf-8"
        )
        begin = policy.index("namespace MegaMoeConfig {")
        end = policy.index("} // namespace MegaMoeConfig", begin) + len(
            "} // namespace MegaMoeConfig"
        )
        tiling_header = (
            ROOT / "op_kernel/arch22/moe_permute_prologue/moe_permute_prologue_tiling.h"
        )
        cpp = HARNESS.replace(
            "@POLICY@",
            f'#include "{tiling_header}"\n#define MEGA_MOE_POLICY_HOST_DEVICE\n'
            + policy[begin:end],
        )
        cpp = cpp.replace("@METHODS@", "\n".join(bodies)).replace("@DRAIN@", drain)
        cpp = cpp.replace("@CREDIT_BATCH@", batch).replace(
            "#include <mutex>", "#include <mutex>\n#include <numeric>"
        )
        work = ROOT.parents[1] / ".work/mega-moe-pr17607"
        work.mkdir(parents=True, exist_ok=True)
        cls.scratch = tempfile.TemporaryDirectory(prefix="host-regression-", dir=work)
        cls.addClassCleanup(cls.scratch.cleanup)
        cpp_path = Path(cls.scratch.name) / "a3_dispatch.cpp"
        cpp_path.write_text(cpp, encoding="utf-8")
        cls.binary = cpp_path.with_suffix("")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O0",
                "-g",
                "-pthread",
                str(cpp_path),
                "-o",
                str(cls.binary),
            ],
            check=True,
            timeout=60,
        )

    def test_batched_dispatch_shape_by_platform(self):
        subprocess.run([str(self.binary), "selector"], check=True, timeout=10)

    def test_uneven_dispatch_two_rounds(self):
        subprocess.run([str(self.binary), "dispatch"], check=True, timeout=10)

    def test_compact_dispatch_two_rounds(self):
        subprocess.run([str(self.binary), "compact"], check=True, timeout=10)

    def test_nine_then_three_activation_segments(self):
        subprocess.run([str(self.binary), "credit"], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
