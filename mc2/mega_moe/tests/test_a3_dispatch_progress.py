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
#include <limits>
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
@POLICY@
namespace AscendC {
struct int4b_t {};
enum class HardEvent { MTE3_S };
template<class T> struct GlobalTensor {
    T* data;
    GlobalTensor operator[](uint64_t offset) const { return {data + offset}; }
};
template<int Mode> void CrossCoreWaitFlag(uint16_t flag) { bus.Wait(flag); }
template<int Mode, int Pipe> void CrossCoreSetFlag(uint16_t flag) { bus.Set(flag); }
template<bool Hard> void SyncAll() {}
// Simulate the first wave still being visible on a reused progress slot.
uint32_t* progressBase = nullptr;
std::array<uint32_t, 40> reads{};
uint32_t ReadGmBypassDCache(uint32_t* value) {
    if (progressBase != nullptr) {
        constexpr auto stride = MegaMoeConfig::DISPATCH_PROGRESS_STRIDE_BYTES / sizeof(uint32_t);
        const auto slot = (value - progressBase) / stride;
        if (++reads.at(slot) == 1) return slot + 1;
    }
    return *value;
}
}
template<AscendC::HardEvent Event> void SyncEvent() {}
void gm_dcci(uint32_t*) {}
struct Shape {
    uint32_t rows = 512, columns = 1024;
    uint32_t n() const { return columns; }
    uint32_t m() const { return rows; }
    uint32_t k() const { return 4; }
};
struct Params {
    uint32_t topK = 8;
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
template<bool Compact = false, bool Batched = true> struct KernelHarness {
    static constexpr bool BatchedDispatch = Batched, DedupOn_ = false, COMPACT_INDEX_ROUTING = Compact;
    using ElementB = int8_t;
    bool isCombineV1 = false;
    @CREDIT_CONSTANTS@
    static constexpr bool kSupportsAivBatchOverlap = false; // BF16 only.
    uint32_t overlapGmm1Producers_ = 0;
    static constexpr uint16_t ACTIVATION_CREDIT_FLAG = SYNCFLAG_SHARED_GMM1_C2V;
    uint32_t coreIdx = 0, coreNum = 3, expertPerRankAligned = 4, nSyncSwiglu = 0;
    Table cumsumMM, ubTokenPerExpertCache, ubPreSumBeforeRankCache;
    std::vector<uint32_t> dequantSum = std::vector<uint32_t>(8);
    static constexpr uint32_t maxPeers = MegaMoeConfig::A3_DISPATCH_PROGRESS_MAX_EP;
    std::array<uint32_t, 40 * MegaMoeConfig::DISPATCH_PROGRESS_STRIDE_BYTES / sizeof(uint32_t)> progress{};
    struct { uint8_t* ptrDispatchProgress; } workspaceInfo{reinterpret_cast<uint8_t*>(progress.data())};
    std::array<bool, maxPeers> masked{};
    std::array<std::vector<std::array<int8_t, 4>>, maxPeers> remote;
    std::array<std::vector<float>, maxPeers> remoteScale;
    std::vector<std::array<int8_t, 4>> input;
    std::vector<float> scale;
    std::vector<int8_t> physicalInput;
    std::vector<uint32_t> copies, consumedRows;
    uint32_t compactCopies = 0;
    bool IsRankMasked(uint32_t peer) const { return masked.at(peer); }
    // Only needed for parsing the discarded W4A8 branch of this W8A8 harness.
    template<bool> bool IsActivationBoundary(const Params&, uint32_t) { return false; }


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
    assert(!test.UseGmm1RowSegments(params)); // Padded expert slots.
    params.gmm1InputExpertSlotWidth = params.problemShape.k();
    assert(test.UseGmm1RowSegments(params) == !Compact);
    params.gmm1InputExpertSlotWidth = 8;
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
                test.DispatchRecvExpertsByProgress(params, first, tail, pingpong, params.dispatchProducerCount);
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
        test.DispatchRecvExpertsByProgress(params, first, tail, pingpong, params.dispatchProducerCount);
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

// Non-batched shapes keep their original chunk policy. At EP16 the third
// expert straddles two 40-AIV waves; at EP4 the last wave has idle producers.
void progressWithoutBatch() {
    for (uint32_t ep : {2U, 4U, 8U, 16U}) {
        KernelHarness<false, false> test;
        Params params;
        params.EP = ep;
        params.dispatchProducerCount = test.coreNum = 40;
        const uint32_t tasks = ep * params.expertPerRank;
        test.ubTokenPerExpertCache.data.assign(tasks, 1);
        test.input.resize(tasks);
        test.scale.resize(tasks);
        test.physicalInput.resize(tasks * params.gmm1InputExpertSlotWidth);
        test.copies.resize(tasks);
        for (uint32_t peer = 0; peer < ep; ++peer) {
            for (uint32_t group = 0; group < params.expertPerRank; ++group) {
                test.cumsumMM.data.push_back(peer + 1);
                test.ubPreSumBeforeRankCache.data.push_back(group);
                test.remote[peer].push_back({static_cast<int8_t>(peer), static_cast<int8_t>(group), 0, 0});
                test.remoteScale[peer].push_back(static_cast<float>(group * ep + peer));
            }
        }
        for (test.coreIdx = 0; test.coreIdx < test.coreNum; ++test.coreIdx) {
            uint32_t first = 0, tail = 0;
            int32_t pingpong = 0;
            test.StoreDispatchProgress(0);
            test.DispatchRecvExpertsByProgress(params, first, tail, pingpong, params.dispatchProducerCount);
            assert(first == 2 * ep && tail == 2 * ep);
        }
        if (ep == 16) {
            // Expert 2 spans tasks 32..47. Slots 0..7 must be read again for the second wave.
            AscendC::reads.fill(0);
            AscendC::progressBase = test.progress.data();
            test.WaitDispatchExpert(params, 2);
            AscendC::progressBase = nullptr;
            for (uint32_t slot = 0; slot < 40; ++slot) {
                const uint32_t expectedReads = slot < 8 ? 2 : (slot >= 32 ? 1 : 0);
                assert(AscendC::reads[slot] == expectedReads);
            }
        }
        for (uint32_t group = 0; group < params.expertPerRank; ++group) {
            test.WaitDispatchExpert(params, group);
            for (uint32_t peer = 0; peer < ep; ++peer) {
                const auto row = group * ep + peer;
                assert(test.input[row] == test.remote[peer][group]);
                assert(test.copies[row] == 1 && test.scale[row] == row);
            }
        }
    }
}

void selector() {
    Params params;
    KernelHarness<false, false> single;
    static_assert(decltype(single)::kSupportsGroupPipeline);
    static_assert(!KernelHarness<false, true>::kSupportsGroupPipeline);
    static_assert(!KernelHarness<true, false>::kSupportsGroupPipeline);
    params.gmm1InputExpertSlotWidth = params.problemShape.k();
    assert(single.UseGmm1RowSegments(params));
    params.sharedExpertNum = 1;
    assert(!single.UseGmm1RowSegments(params));
    assert(single.UseMultiRowActivation(params));
    params.sharedExpertNum = 0;
    params.EP = 8;
    params.expertPerRank = 64;
    assert(single.UseMultiRowActivation(params));
    params.problemShape.columns = 1280;
    assert(single.UseMultiRowActivation(params));
    params.expertPerRank = 65;
    assert(!single.UseMultiRowActivation(params));
    params.expertPerRank = 64;
    for (uint32_t width : {768U, 1024U, 1280U}) {
        params.problemShape.columns = 2 * width;
        assert(!single.UseMultiRowActivation(params));
        assert(single.UseGmm1RowSegments(params));
    }
    params.problemShape.columns = 1024;
    params.problemShape.rows = 513;
    single.InitCombineMode(params);
    assert(single.UseGmm1RowSegments(params) && !single.isCombineV1 && !single.ComputePipeEligible(1));
    // Progress rules out CombineV1 even when shared experts or padded slots rule out row segments.
    params.sharedExpertNum = 1;
    single.InitCombineMode(params);
    assert(!single.UseGmm1RowSegments(params) && !single.isCombineV1 && !single.ComputePipeEligible(1));
    params.sharedExpertNum = 0;
    params.gmm1InputExpertSlotWidth = params.problemShape.n() / 2;
    single.InitCombineMode(params);
    assert(!single.UseGmm1RowSegments(params) && !single.isCombineV1 && !single.ComputePipeEligible(1));
    params.gmm1InputExpertSlotWidth = params.problemShape.k();
    params.dispatchProducerCount = 0;
    assert(!single.UseGmm1RowSegments(params));
    assert(!single.UseMultiRowActivation(params));
    single.InitCombineMode(params);
    assert(single.isCombineV1);
    assert(single.ComputePipeEligible(1) && !single.ComputePipeEligible(2));
    params.problemShape.rows = 512;
    single.InitCombineMode(params);
    assert(!single.isCombineV1 && !single.ComputePipeEligible(1));

    using MegaMoeConfig::UseA3SingleWindowProgress;
    static_assert(UseA3SingleWindowProgress(2, 1024, true, true, false));
    static_assert(UseA3SingleWindowProgress(4, 2560, true, true, false));
    static_assert(UseA3SingleWindowProgress(8, 8192, true, true, false));
    static_assert(UseA3SingleWindowProgress(16, 4096, true, true, false));
    static_assert(!UseA3SingleWindowProgress(16, 4608, true, true, false));
    static_assert(!UseA3SingleWindowProgress(4, 4608, true, false, false));
    static_assert(UseA3SingleWindowProgress(8, 2048, true, false, false));
    static_assert(!UseA3SingleWindowProgress(8, 2560, true, false, false));
    static_assert(!UseA3SingleWindowProgress(4, 2560, true, true, true));
    static_assert(!UseA3SingleWindowProgress(2, 2048, false, false, false));
    static_assert(!UseA3SingleWindowProgress(17, 2048, true, true, false));
    static_assert(!UseA3SingleWindowProgress(0, 2048, true, true, false));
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

namespace AscendC {
template<class T> struct LocalTensor {
    T* data;
    T GetValue(uint32_t i) const { return data[i]; }
    void SetValue(uint32_t i, T value) { data[i] = value; }
};
struct CopyArgs { uint32_t rows, bytes, srcGap, dstGap, pad; };
template<class T>
void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, CopyArgs args) {
    assert(args.rows == 2 && args.bytes == 16 && args.srcGap == 1);
    for (uint32_t i = 0; i < args.rows; ++i) {
        std::copy_n(src.data + i * (args.bytes + args.srcGap * 32) / sizeof(T), args.bytes / sizeof(T),
                    dst.data + i * (args.bytes + args.dstGap) / sizeof(T));
    }
}
}
@INPUT_ROW@
@PAIR_COPY@

template<class Index>
void checkRoutes(uint32_t base) {
    Index slots[] = {static_cast<Index>(base + 15), static_cast<Index>(base + 1), static_cast<Index>(base + 8)};
    int32_t routes[3] = {};
    constexpr uint32_t rankBits = 7U << Mc2Tiling::MegaMoeCompactIndex::ROUTE_SLOT_BITS;
    CompactIndexInt4InputRow<Index> gather{{routes}, {slots}, base, rankBits, 4};
    assert(gather(0) == 3 && gather(1) == 0 && gather(2) == 2);
    assert(routes[0] == (rankBits | 15) && routes[1] == (rankBits | 1) && routes[2] == (rankBits | 8));
}

void w4Routes() {
    checkRoutes<int16_t>(32752);
    checkRoutes<int32_t>(32768);
    // A partial column tile leaves one 32-byte gap between the two source rows.
    int16_t input[32] = {};
    std::fill_n(input, 8, 11);
    std::fill_n(input + 24, 8, 22);
    for (uint32_t second : {3U, 5U}) {
        int16_t output[64] = {};
        AscendC::GlobalTensor<int16_t> dst{output};
        AscendC::LocalTensor<int16_t> src{input};
        assert(CopyCompactIndexPair(dst, src, 2, second, 8, 8, 1));
        for (uint32_t i = 0; i < 64; ++i) {
            assert(output[i] == (i / 8 == 2 ? 11 : i / 8 == second ? 22 : 0));
        }
        assert(!CopyCompactIndexPair(dst, src, 2, 2, 8, 8, 1));
        assert(!CopyCompactIndexPair(dst, src, 2, 1, 8, 8, 1));
        assert(!CopyCompactIndexPair(dst, src, 2, 3, 8, 4, 1));
        assert(!CopyCompactIndexPair(dst, src, 0, 65537, 8, 32768, 1));
    }
}

struct GemmCoord {
    uint32_t rows, cols, depth;
    uint32_t m() const { return rows; }
    uint32_t n() const { return cols; }
};
struct W4CombineHarness {
    using ElementB = AscendC::int4b_t;
    static constexpr bool COMPACT_INDEX_ROUTING = true;
    static constexpr int SUBBLOCK_NUM_PER_AIC = 2, CROSS_CORE_FLAG_MAX_SET_COUNT = 8, MSD_ROWS_PER_TOKEN = 4;
    struct L1TileShape { static constexpr uint32_t M = 128, N = 256; };
    struct Params { float* ptrBias2 = nullptr; int listLen = 0; };
    int gmC2 = 0, gmPerTokenScale2 = 0, preSumBeforeRank = 0;
    uint32_t nextOddRowOwner_ = 0;
    template<class CombineEpilogue>
    @WRITE_COMBINE@
};

void w4Tail() {
    for (uint32_t initial : {0U, 1U}) {
        W4CombineHarness aiv[2];
        aiv[0].nextOddRowOwner_ = aiv[1].nextOddRowOwner_ = initial;
        uint32_t owner = initial;
        for (uint32_t rows : {4U, 64U, 68U, 128U, 100U, 96U, 32U}) {
            std::vector<int> visits(rows);
            uint32_t calls[2] = {};
            for (uint32_t sub = 0; sub < 2; ++sub) {
                auto record = [&](int, int, float*, GemmCoord coord, GemmCoord shape, uint32_t, uint32_t, int, int) {
                    ++calls[sub];
                    assert(shape.m() > 0 && shape.m() <= 32);
                    for (uint32_t i = 0; i < shape.m(); ++i) ++visits.at(coord.m() - 128 + i);
                };
                int32_t sync = 1; // Group 0 is already ready.
                aiv[sub].WriteCombineTile({}, record, {1, 0, 0}, {rows, 256, 1}, 0, 0, sub, 32, sync);
            }
            assert(std::all_of(visits.begin(), visits.end(), [](int n) { return n == 1; }));
            if (((rows + 31) / 32) % 2) {
                assert(calls[owner] == calls[1 - owner] + 1);
                owner ^= 1U;
            } else {
                assert(calls[0] == calls[1]);
            }
        }
    }
}

int main(int argc, char** argv) {
    assert(argc == 2);
    if (std::string(argv[1]) == "dispatch") dispatchRounds<false>();
    else if (std::string(argv[1]) == "compact") dispatchRounds<true>();
    else if (std::string(argv[1]) == "w4_routes") w4Routes();
    else if (std::string(argv[1]) == "w4_tail") w4Tail();
    else if (std::string(argv[1]) == "progress") progressWithoutBatch();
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
            "UseGmm1RowSegments",
            "UseMultiRowActivation",
            "InitCombineMode",
            "ComputePipeEligible",
            "PublishGmm1Rows",
            "DispatchProgressSlot",
            "StoreDispatchProgress",
            "WaitDispatchExpert",
            "DispatchPeerRows",
            "DispatchRecvExpertsByProgress",
            "ActivateRowSegments",
        )
        # DispatchProgressSlot returns an attributed pointer, not a scalar.
        slot_start = source.index(
            "    CATLASS_DEVICE __gm__ uint32_t* DispatchProgressSlot"
        )
        slot_end = source.index("\n    }", slot_start) + len("\n    }")
        pipeline = source.index("static constexpr bool kSupportsGroupPipeline")
        bodies = [source[pipeline : source.index(";", pipeline) + 1]]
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
        start = source.index("static constexpr uint32_t ACTIVATION_CREDIT_BATCH")
        stop = (
            source.index(";", source.index("ACTIVATION_CREDIT_RETURN_STEP", start)) + 1
        )
        credit_constants = source[start:stop]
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
        compact = (KERNEL.parent / "mega_moe_kernel_a3_compact_index.hpp").read_text(
            encoding="utf-8"
        )
        start = compact.index("struct CompactIndexInt4InputRow")
        stop = compact.index("};", start) + 2
        cpp = cpp.replace(
            "@INPUT_ROW@", "template<class Index>\n" + compact[start:stop]
        )
        epilogue = (KERNEL.parent / "utils/block_epilogue_pertoken_v2.hpp").read_text(
            encoding="utf-8"
        )
        start = epilogue.index("constexpr uint32_t COMPACT_INDEX_PAIR_ROWS")
        stop = epilogue.index("namespace detail", start)
        cpp = cpp.replace("@PAIR_COPY@", epilogue[start:stop])
        cpp = cpp.replace("@WRITE_COMBINE@", method(source, "WriteCombineTile"))
        cpp = cpp.replace("@METHODS@", "\n".join(bodies)).replace("@DRAIN@", drain)
        cpp = cpp.replace("@CREDIT_CONSTANTS@", credit_constants).replace(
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

    def test_w4a8_compact_slot_and_pair_copy(self):
        subprocess.run([str(self.binary), "w4_routes"], check=True, timeout=10)

    def test_w4a8_odd_tail_ownership(self):
        subprocess.run([str(self.binary), "w4_tail"], check=True, timeout=10)

    def test_batched_dispatch_shape_by_platform(self):
        subprocess.run([str(self.binary), "selector"], check=True, timeout=10)

    def test_uneven_dispatch_two_rounds(self):
        subprocess.run([str(self.binary), "dispatch"], check=True, timeout=10)

    def test_compact_dispatch_two_rounds(self):
        subprocess.run([str(self.binary), "compact"], check=True, timeout=10)

    def test_progress_without_batch_ep2_to_ep16(self):
        subprocess.run([str(self.binary), "progress"], check=True, timeout=10)

    def test_nine_then_three_activation_segments(self):
        subprocess.run([str(self.binary), "credit"], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
