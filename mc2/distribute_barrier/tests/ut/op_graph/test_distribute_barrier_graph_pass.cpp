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
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "graph/graph.h"
#include "graph/operator.h"
#include "register/register_custom_pass.h"
#include "platform/platform_info.h"
#include "../../../op_api/distribute_barrier_base.h"

namespace {
struct BarrierGraphState {
    bool active = false;
    std::string soc = "Ascend950PR_957c";
    std::string reason;
    int32_t support = BARRIER_GRAPH_SUPPORTED;
    bool symbolAvailable = true;
    uint32_t queries = 0;
    uint32_t arch = 0;
};

BarrierGraphState& State()
{
    static BarrierGraphState state;
    return state;
}

ge::CustomPassFunc& BarrierPass()
{
    static ge::CustomPassFunc pass;
    return pass;
}

int32_t MockGraphSupport(const char*, int64_t, uint32_t arch, char* reason, size_t capacity)
{
    auto& state = State();
    ++state.queries;
    state.arch = arch;
    if (capacity > 0U) {
        const auto count = std::min(state.reason.size(), capacity - 1U);
        std::memcpy(reason, state.reason.data(), count);
        reason[count] = '\0';
    }
    return state.support;
}

ge::GNode AddBarrier(ge::Graph& graph, const std::string& group = "barrier")
{
    auto node = graph.AddNodeByOp(ge::Operator("barrier", "DistributeBarrier"));
    ge::AscendString groupValue(group.c_str());
    EXPECT_EQ(node.SetAttr("group", groupValue), ge::GRAPH_SUCCESS);
    int64_t worldSize = 2;
    EXPECT_EQ(node.SetAttr("world_size", worldSize), ge::GRAPH_SUCCESS);
    return node;
}
} // namespace

extern "C" void* __real_dlsym(void* handle, const char* name);

extern "C" void* __wrap_dlsym(void* handle, const char* name)
{
    if (State().active && std::strcmp(name, "BarrierCheckGraphSupportForArch") == 0) {
        return State().symbolAvailable ? reinterpret_cast<void*>(&MockGraphSupport) : nullptr;
    }
    return __real_dlsym(handle, name);
}

TEST(DistributeBarrierSymbolLookupTest, ForwardsRealSymbols)
{
    EXPECT_NE(dlsym(RTLD_DEFAULT, "malloc"), nullptr);
    State().active = true;
    EXPECT_NE(dlsym(RTLD_DEFAULT, "malloc"), nullptr);
    State().active = false;
    EXPECT_EQ(dlsym(RTLD_DEFAULT, "BarrierCheckGraphSupportForArch"),
              __real_dlsym(RTLD_DEFAULT, "BarrierCheckGraphSupportForArch"));
}

namespace ge {
PassReceiver::PassReceiver(PassRegistrationData& registration)
{
    if (registration.GetPassName() == "DistributeBarrierGraphCheck") {
        BarrierPass() = registration.GetCustomPassFn();
    }
}

graphStatus CustomPassContext::GetOptionValue(const AscendString& key, AscendString& value) const
{
    if (key != "ge.socVersion" || State().soc.empty()) {
        return GRAPH_FAILED;
    }
    value = AscendString(State().soc.c_str());
    return GRAPH_SUCCESS;
}
} // namespace ge

class DistributeBarrierGraphPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        State() = BarrierGraphState{};
        State().active = true;
        ASSERT_TRUE(static_cast<bool>(BarrierPass()));
        ASSERT_EQ(fe::PlatformInfoManager::GeInstance().InitializePlatformInfo(), 0U);
        graph_ = std::make_shared<ge::Graph>("barrier_graph_ut");
    }

    void TearDown() override
    {
        State() = BarrierGraphState{};
    }

    ge::GraphPtr graph_;
    ge::CustomPassContext context_;
};

TEST_F(DistributeBarrierGraphPassTest, NoBarrierDoesNotRequirePlatformOrOpapi)
{
    State().soc.clear();
    State().symbolAvailable = false;
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().queries, 0U);
}

TEST_F(DistributeBarrierGraphPassTest, InvalidAttributesFailBeforeQuery)
{
    auto node = graph_->AddNodeByOp(ge::Operator("barrier", "DistributeBarrier"));
    ge::AscendString group("barrier");
    ASSERT_EQ(node.SetAttr("group", group), ge::GRAPH_SUCCESS);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("world_size"), std::string::npos);
    for (const std::string invalidGroup : {std::string{}, std::string(128, 'g')}) {
        graph_ = std::make_shared<ge::Graph>("invalid_group");
        AddBarrier(*graph_, invalidGroup);
        EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
        EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("Invalid group length"), std::string::npos);
    }
    EXPECT_EQ(State().queries, 0U);
}

TEST_F(DistributeBarrierGraphPassTest, A3DoesNotRequireNewOpapiSymbol)
{
    State().soc = "Ascend910_9391";
    State().symbolAvailable = false;
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().queries, 0U);
}

TEST_F(DistributeBarrierGraphPassTest, A5TargetIsUsedForQuery)
{
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().arch, 3510U);
    EXPECT_EQ(State().queries, 1U);
}

TEST_F(DistributeBarrierGraphPassTest, UninitializedCommIsRejected)
{
    State().support = BARRIER_GRAPH_UNSUPPORTED;
    State().reason =
        "HCCL communication handle is unavailable; initialize the communication group before GE compilation";
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("before GE compilation"), std::string::npos);
}

TEST_F(DistributeBarrierGraphPassTest, UnsupportedTopologyInSubgraphIsRejected)
{
    State().support = BARRIER_GRAPH_UNSUPPORTED;
    State().reason = "Topology is not single-UB; use ACL Graph";
    ge::Graph child("barrier_child");
    AddBarrier(child);
    auto parent = graph_->AddNodeByOp(ge::Operator("loop", "While"));
    ASSERT_EQ(parent.SetSubgraph("body", child), ge::GRAPH_SUCCESS);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    const std::string reason = context_.GetErrorMessage().GetString();
    EXPECT_NE(reason.find("GE graph compilation rejected"), std::string::npos);
    EXPECT_NE(reason.find("Ascend950PR_957c"), std::string::npos);
    EXPECT_NE(reason.find("use ACL Graph"), std::string::npos);
}

TEST_F(DistributeBarrierGraphPassTest, QueryFailuresAreReportedAndRecoverable)
{
    constexpr int32_t legacyDeferredStatus = 2;
    AddBarrier(*graph_);
    for (int32_t status : {-1, legacyDeferredStatus}) {
        State().support = status;
        EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
        EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("invalid status=" + std::to_string(status)),
                  std::string::npos);
    }

    State().support = BARRIER_GRAPH_SUPPORTED;
    State().symbolAvailable = false;
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("BarrierCheckGraphSupportForArch"),
              std::string::npos);

    const auto queries = State().queries;
    State().symbolAvailable = true;
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().queries, queries + 1U);
}

TEST_F(DistributeBarrierGraphPassTest, MissingSocRequiresCompilationPlatform)
{
    State().soc.clear();
    fe::OptionalInfos optional;
    optional.Init();
    optional.SetSocVersion("");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("Target NpuArch is unavailable"),
              std::string::npos);
    EXPECT_EQ(State().queries, 0U);

    graph_ = std::make_shared<ge::Graph>("compilation_platform");
    State().symbolAvailable = false;
    optional.SetSocVersion("Ascend910_9391");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().queries, 0U);
    optional.SetSocVersion("");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
}
