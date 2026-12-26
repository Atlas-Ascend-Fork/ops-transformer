/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "distribute_barrier_tiling_def.h"
#include "../../../../common/op_kernel/mc2_distribute_base.h"
#include "../../../../common/op_kernel/mc2_kernel_context.h"

extern "C" __global__ __aicore__ void distribute_barrier(GM_ADDR xRef, GM_ADDR timeOut, GM_ADDR elasticInfo,
                                                         GM_ADDR xRefOut, GM_ADDR workspaceGM, GM_ADDR tilingGM);

extern uint8_t* g_hcclContextReserved[2];

class DistributeBarrierTest : public testing::Test {
protected:
    static constexpr size_t WINDOW_BYTES = 2U * 1024U * 1024U;
    static constexpr uint32_t FLAG_ELEMS = Mc2Barrier::BLOCK_BYTES / sizeof(float);
    static constexpr uint32_t SELECTOR_STRIDE = Mc2Barrier::BLOCK_BYTES * sizeof(uint32_t);

    void SetUp() override
    {
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        g_hcclContextReserved[0] = Allocate(sizeof(HcclOpResParam));
        ASSERT_NE(g_hcclContextReserved[0], nullptr);
    }

    uint8_t* Allocate(size_t bytes)
    {
        auto* memory = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
        if (memory == nullptr) {
            ADD_FAILURE() << "GmAlloc failed, bytes=" << bytes;
            return nullptr;
        }
        std::memset(memory, 0, bytes);
        allocations_.push_back(memory);
        return memory;
    }

    void TearDown() override
    {
        for (auto* memory : allocations_) {
            AscendC::GmFree(memory);
        }
        allocations_.clear();
        g_hcclContextReserved[0] = nullptr;
    }

    std::vector<uint8_t*> allocations_;
};

TEST_F(DistributeBarrierTest, DistributeBarrierTest10000)
{
    constexpr uint32_t world = 384U;
    constexpr uint32_t cores = 24U;
    auto* local = Allocate(WINDOW_BYTES);
    ASSERT_NE(local, nullptr);
    auto* remote = Allocate(WINDOW_BYTES);
    ASSERT_NE(remote, nullptr);
    auto* relation = reinterpret_cast<HcclRankRelationResV2*>(Allocate(sizeof(HcclRankRelationResV2)));
    ASSERT_NE(relation, nullptr);
    relation->windowsExp = reinterpret_cast<uint64_t>(remote);
    auto* context = reinterpret_cast<HcclOpResParam*>(g_hcclContextReserved[0]);
    context->localUsrRankId = 0;
    context->rankSize = world;
    context->localWindowsExp = reinterpret_cast<uint64_t>(local);
    for (uint32_t rank = 1; rank < world; ++rank) {
        context->remoteRes[rank].nextDevicePtr = reinterpret_cast<uint64_t>(relation);
    }
    auto* tiling = Allocate(sizeof(DistributeBarrierTilingData));
    ASSERT_NE(tiling, nullptr);
    auto& info = reinterpret_cast<DistributeBarrierTilingData*>(tiling)->distributeBarrierInfo;
    info.worldSize = world;
    info.aivNum = cores;
    info.isInputTimeOut = true;
    auto* timeout = reinterpret_cast<int32_t*>(Allocate(sizeof(int32_t)));
    ASSERT_NE(timeout, nullptr);
    *timeout = std::numeric_limits<int32_t>::max();
    for (uint32_t bank = 0; bank < 2U; ++bank) {
        for (uint32_t rank = 0; rank < world; ++rank) {
            auto* flag =
                reinterpret_cast<float*>(local + bank * Mc2Barrier::LEGACY_BANK_BYTES + rank * Mc2Barrier::SLOT_BYTES);
            std::fill(flag, flag + FLAG_ELEMS, 1.0F);
        }
        ICPU_RUN_KF(distribute_barrier, cores, nullptr, reinterpret_cast<GM_ADDR>(timeout), nullptr, nullptr, nullptr,
                    tiling);
        for (uint32_t rank = 0; rank < world; ++rank) {
            const auto* flag = reinterpret_cast<const float*>(local + bank * Mc2Barrier::LEGACY_BANK_BYTES +
                                                              rank * Mc2Barrier::SLOT_BYTES);
            EXPECT_TRUE(std::all_of(flag, flag + FLAG_ELEMS, [](float value) { return value == 0.0F; }));
        }
        for (uint32_t core = 0; core < cores; ++core) {
            EXPECT_EQ(*reinterpret_cast<const uint32_t*>(local + Mc2Barrier::LegacyStateOffset(world) +
                                                         core * SELECTOR_STRIDE),
                      1U - bank);
        }
        const auto* signal = reinterpret_cast<const float*>(remote + bank * Mc2Barrier::LEGACY_BANK_BYTES);
        EXPECT_TRUE(std::all_of(signal, signal + FLAG_ELEMS, [](float value) { return value == 1.0F; }));
    }
}
