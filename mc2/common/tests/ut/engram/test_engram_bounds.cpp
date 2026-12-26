/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cassert>
#include "moe_engram_oom.h"
#include "moe_engram_checks.h"
#include "moe_engram_window.h"

using namespace Mc2Kernel;

template <class F>
void ExpectTrap(F run)
{
    try {
        run();
    } catch (const AscendC::DeviceTrap&) {
        return;
    }
    assert(false && "expected AscendC::Trap()");
}

void TestRegistration()
{
    using AscendC::g_engramRanges;
    using Ranges = std::vector<AscendC::Range>;
    const uint64_t windows[] = {0x3000, 0, 0x5000, 0x6000};
    RegisterEngramTrainingTables<true>(0x1000, 0x2000, 4, 128, 8);
    RegisterEngramWindows(windows, 2, 4, 256);
    assert((g_engramRanges == Ranges{{0x1000, 512}, {0x2000, 32}, {0x5000, 256}, {0x3000, 256}, {0x6000, 256}}));
    g_engramRanges.clear();
    RegisterEngramTrainingTables<false>(0x1000, 0x2000, 4, 128, 8);
    RegisterEngramTrainingTables<true>(0x1000, 0x2000, 0, 128, 8);
    RegisterEngramWindows(windows, 0, 4, 0);
    assert((g_engramRanges == Ranges{{0x1000, 512}}));
}

void TestFetchLayout()
{
    using namespace EngramWindow;
    assert(FetchSendCores(1) == 1 && FetchSendCores(7) == 3 && FetchSendCores(8) == 4);
    assert(FetchGroups(1, 2) == 1 && FetchGroups(8, 2) == 4);
    auto check = [](uint64_t window, uint32_t groups, uint64_t row) {
        const auto slots = FetchLayout(window, 2, groups, row);
        CheckEngramFetchSlots(slots.indicesPerSlot, slots.rowsPerSlot);
        return slots;
    };
    check(2816, 1, 1024);
    ExpectTrap([&] { check(2816, 2, 1024); });
    // 双 rank、双组的容量预算包含 640 字节计数区、256 字节索引区和四行负载。
    auto slots = check(4992, 2, 1024);
    assert(slots.header.countFlagOffset == 64 && slots.header.indicesWriteOffset == 128);
    assert(slots.header.indicesReadOffset == 192 && slots.header.tokenWriteOffset == 256);
    assert(slots.header.tokenReadOffset == 384 && slots.header.sendCountOffset == 512);
    assert(slots.header.indicesDataOffset == 576);
    assert(slots.indexArea == 256 && slots.indexSlotBytes == 32 && slots.tokenSlotBytes == 1024);
    ExpectTrap([&] { check(4991, 2, 1024); });
    ExpectTrap([&] { check(512, 1, 1024); });
    // 剩余空间达到 6450 字节时，索引区的 1/50 份额超过 128 字节边界。
    assert(FetchLayout(6705, 1, 1, 6304).rowsPerSlot == 1);
    slots = FetchLayout(6706, 1, 1, 6304);
    assert(slots.indexArea == 256);
    ExpectTrap([&] { CheckEngramFetchSlots(slots.indicesPerSlot, slots.rowsPerSlot); });
    ExpectTrap([] { CheckEngramFetchSlots(0, 1); });
}

void TestGradLayout()
{
    CheckEngramJobBudget(2);
    ExpectTrap([] { CheckEngramJobBudget(0); });
    ExpectTrap([] { CheckEngramJobBudget(1); });
    using namespace EngramWindow;
    assert(GradPipelines(2, 4, 8) == 1 && GradPipelines(128, 2, 8) == 8);
    auto check = [](uint64_t window, uint32_t pipelines) {
        const auto slots = GradLayout(window, 2, pipelines, 128, 8, 1024);
        CheckEngramGradSlots(slots.rowsPerSlot);
        return slots;
    };
    check(16704, 1);
    ExpectTrap([&] { check(16704, 2); });
    auto slots = check(16896, 2);
    assert(slots.counterRegionBytes == 128 && slots.dataOffset == 512 && slots.tokenSlotBytes == 1024);
    ExpectTrap([&] { check(16895, 2); });
    assert(GradLayout(512, 2, 2, 128, 8, INT64_MAX).rowsPerSlot == 0);
}

void TestCountsAndSf()
{
    CheckEngramRanks(1, 2, 2, 1024);
    ExpectTrap([] { CheckEngramRanks(2, 2, 2, 1024); });
    ExpectTrap([] { CheckEngramRanks(0, 2, 1, 1024); });
    ExpectTrap([] { CheckEngramRanks(0, 1025, 1025, 1024); });
    CheckEngramSourceRank(1, 2);
    ExpectTrap([] { CheckEngramSourceRank(-1, 2); });
    ExpectTrap([] { CheckEngramSourceRank(2, 2); });
    CheckEngramGradientRow(1, 2, 4, 5);
    ExpectTrap([] { CheckEngramGradientRow(-1, 2, 0, 5); });
    ExpectTrap([] { CheckEngramGradientRow(2, 2, 2, 5); });
    ExpectTrap([] { CheckEngramGradientRow(1, 2, -1, 5); });
    ExpectTrap([] { CheckEngramGradientRow(1, 2, 5, 5); });
    CheckEngramSfRows(0, 0, 2, 16);
    CheckEngramSfRows(1, 32, 2, 16);
    ExpectTrap([] { CheckEngramSfRows(1, 31, 2, 16); });
    CheckEngramCountPrefix(2, 5, 5);
    ExpectTrap([] { CheckEngramCountPrefix(-1, 4, 5); });
    ExpectTrap([] { CheckEngramCountPrefix(3, 6, 5); });
    ExpectTrap([] { CheckEngramCountPrefix(1, INT32_MAX + 1LL, INT64_MAX); });
    CheckEngramGradCounts(3, 3, true);
    CheckEngramGradCounts(3, 0, false);
    ExpectTrap([] { CheckEngramGradCounts(3, 2, true); });
    ExpectTrap([] { CheckEngramGradCounts(-1, 0, false); });
    ExpectTrap([] { CheckEngramGradCounts(0, -1, false); });
    CheckEngramRowTotal(5, 5);
    ExpectTrap([] { CheckEngramRowTotal(4, 5); });
    ExpectTrap([] { CheckEngramRowTotal(6, 5); });
    CheckEngramReceiveRows(5, 5);
    ExpectTrap([] { CheckEngramReceiveRows(6, 5); });
    ExpectTrap([] { CheckEngramReceiveRows(-1, 5); });
}

int main()
{
    TestRegistration();
    TestFetchLayout();
    TestGradLayout();
    TestCountsAndSf();
}
