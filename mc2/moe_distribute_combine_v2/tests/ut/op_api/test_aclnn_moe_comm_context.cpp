/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include "gtest/gtest.h"
#include "opdev/platform.h"
#include "../../../../common/op_api/mc2_context.h"

#if HCOMM_VERSION_NUM >= HCCL_CHANNEL_SUPPORT_VERSION
namespace Mc2Aclnn {
namespace {
constexpr auto MTE = CommProtocol::COMM_PROTOCOL_UB_MEM;
constexpr auto URMA = CommProtocol::COMM_PROTOCOL_UBC_CTP;
constexpr ChannelHandle MTE_CHANNEL = 101;
constexpr ChannelHandle URMA_CHANNEL = 202;
constexpr uint64_t RANK_OFFSET = 1024;
} // namespace

struct MoeCommContextTest : testing::Test {
    void CheckDualChannels();
    void CheckCachedCapacity();

    void SetUp() override
    {
        owner_.HcclRankGraphGetLayers = [](HcclComm comm, uint32_t** ids, uint32_t* count) {
            *ids = &static_cast<MoeCommContextTest*>(comm)->layer_;
            *count = 1;
            return HCCL_SUCCESS;
        };
        owner_.HcclGetHcclBuffer = [](HcclComm comm, void** ptr, uint64_t* bytes) {
            auto& window = static_cast<MoeCommContextTest*>(comm)->window_;
            *ptr = window.data();
            *bytes = window.size();
            return HCCL_SUCCESS;
        };
    }

    op::ScopedPlatformNpuArch arch_{Ops::Base::DAV_3510};
    Mc2Context owner_;
    Mc2MoeContext context_{};
    std::array<CommLink, 2> links_{};
    std::array<uint32_t, 2> ranks_{0, 1};
    void* ready_ = &context_;
    uint32_t layer_ = 0;
    std::array<uint8_t, 8192> window_{};
};

void MoeCommContextTest::CheckDualChannels()
{
    owner_.epRankSize_ = 2;
    owner_.buildMoeChannels_ = true;
    owner_.HcclRankGraphGetRanksByLayer = [](HcclComm comm, uint32_t, uint32_t** ranks, uint32_t* count) {
        *ranks = static_cast<MoeCommContextTest*>(comm)->ranks_.data();
        *count = 2;
        return HCCL_SUCCESS;
    };
    owner_.HcclRankGraphGetLinks = [](HcclComm comm, uint32_t, uint32_t, uint32_t, CommLink** links, uint32_t* count) {
        auto& pair = static_cast<MoeCommContextTest*>(comm)->links_;
        pair[0].linkAttr.linkProtocol = MTE;
        pair[1].linkAttr.linkProtocol = URMA;
        *links = pair.data();
        *count = 2;
        return HCCL_SUCCESS;
    };
    owner_.HcclChannelAcquire = [](HcclComm, CommEngine, const HcclChannelDesc* desc, uint32_t n, ChannelHandle* out) {
        if (n != 1 || desc->remoteRank != 1) {
            return HCCL_E_PARA;
        }
        *out = desc->channelProtocol == MTE ? MTE_CHANNEL : URMA_CHANNEL;
        return HCCL_SUCCESS;
    };
    owner_.HcclChannelGetHcclBuffer = [](HcclComm comm, ChannelHandle handle, void** ptr, uint64_t* bytes) {
        EXPECT_EQ(handle, MTE_CHANNEL);
        return static_cast<MoeCommContextTest*>(comm)->owner_.HcclGetHcclBuffer(comm, ptr, bytes);
    };
    ASSERT_EQ(owner_.GetHcclCommResource(this, CommEngine::COMM_ENGINE_AIV, MTE, &context_), ACLNN_SUCCESS);
    EXPECT_EQ(context_.hcommHandle_[0], URMA_CHANNEL);
    EXPECT_EQ(context_.epHcclBuffer_[1], reinterpret_cast<uint64_t>(window_.data()) + RANK_OFFSET);
}

void MoeCommContextTest::CheckCachedCapacity()
{
    owner_.HcclRankGraphGetRankSizeByLayer = [](HcclComm, uint32_t, uint32_t* size) {
        *size = 2;
        return HCCL_SUCCESS;
    };
    owner_.HcclGetRankSize = [](HcclComm, uint32_t* size) {
        *size = 4;
        return HCCL_SUCCESS;
    };
    owner_.HcclEngineCtxGet = [](HcclComm comm, const char*, CommEngine engine, void** ptr, uint64_t* bytes) {
        auto& test = *static_cast<MoeCommContextTest*>(comm);
        const bool cpu = engine == CommEngine::COMM_ENGINE_CPU;
        *ptr = cpu ? static_cast<void*>(&test.ready_) : static_cast<void*>(&test.context_);
        *bytes = cpu ? sizeof(test.ready_) : sizeof(test.context_);
        return HCCL_SUCCESS;
    };
    void* ctx = nullptr;
    uint64_t usable = 0;
    ASSERT_EQ(owner_.ResolveCommContext(this, "ep", "moe_distribute_v2", URMA, ctx, usable), ACLNN_SUCCESS);
    EXPECT_EQ(ctx, &context_);
    EXPECT_EQ(usable, window_.size() - 4 * RANK_OFFSET);
}

TEST_F(MoeCommContextTest, DualChannelsKeepSeparateHandles)
{
    CheckDualChannels();
}

TEST_F(MoeCommContextTest, CachedUrmaReservesOffsetForAllEpRanks)
{
    CheckCachedCapacity();
}
} // namespace Mc2Aclnn
#endif
