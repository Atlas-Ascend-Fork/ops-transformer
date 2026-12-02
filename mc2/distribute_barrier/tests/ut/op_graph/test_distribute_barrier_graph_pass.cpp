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
#include "fallback/fallback_comm_2stages.h"
#include "base/context_builder/op_kernel_run_context_builder.h"
#include "gtest/gtest.h"
#include "graph/graph.h"
#include "graph/operator.h"
#include "register/register_custom_pass.h"
#include "platform/platform_info.h"
#include "rt_soc_spec_mocker.h"
#include "../../../op_api/distribute_barrier_base.h"

namespace ops {
ge::Status DistributeBarrierPrepareFunc(gert::OpExecutePrepareContext* context);
ge::Status DistributeBarrierLaunchFunc(gert::OpExecuteLaunchContext* context);
} // namespace ops

namespace {
struct BarrierGraphState {
    bool active = false;
    std::string soc = "Ascend950PR_957c";
    std::string reason;
    int32_t support = BARRIER_GRAPH_SUPPORTED;
    bool symbolAvailable = true;
    uint32_t queries = 0;
    uint32_t arch = 0;
    bool workspaceSymbolAvailable = true;
    uint64_t workspaceBytes = 16U;
    int prepareStatus = 0;
    int launchStatus = 0;
    uint32_t created = 0;
    uint32_t destroyed = 0;
    void* launchedWorkspace = nullptr;
    uint64_t launchedBytes = 0;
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

void MockResetCache() {}

aclTensor* MockCreateTensor(const int64_t*, uint64_t, aclDataType, const int64_t*, int64_t, aclFormat, const int64_t*,
                            uint64_t, void*)
{
    ++State().created;
    return reinterpret_cast<aclTensor*>(new uint8_t);
}

int MockDestroyTensor(const aclTensor* tensor)
{
    if (tensor != nullptr) {
        ++State().destroyed;
        delete reinterpret_cast<const uint8_t*>(tensor);
    }
    return 0;
}

int MockWorkspace(const aclTensor*, const aclTensor*, const aclTensor*, const char*, int64_t, uint64_t* bytes,
                  aclOpExecutor** executor)
{
    *bytes = State().workspaceBytes;
    *executor = reinterpret_cast<aclOpExecutor*>(&State());
    return State().prepareStatus;
}

int MockLaunch(void* workspace, uint64_t bytes, aclOpExecutor*, const aclrtStream)
{
    State().launchedWorkspace = workspace;
    State().launchedBytes = bytes;
    return State().launchStatus;
}

gert::ContextHolder<gert::KernelContext> MakePrepareContext(gert::Tensor& tensor)
{
    return gert::OpKernelContextBuilder()
        .OpName("barrier")
        .OpType("DistributeBarrier")
        .IOInstanceNum({1, 0, 0}, {1})
        .AppendAttr(ge::AscendString("barrier"))
        .AppendAttr(int64_t{2})
        .Inputs({&tensor, &tensor, nullptr, nullptr, nullptr})
        .Outputs({nullptr, nullptr})
        .Build();
}

gert::ContextHolder<gert::KernelContext> MakeLaunchContext(void* params, void* sizes, void* addresses)
{
    return gert::OpKernelContextBuilder()
        .OpName("barrier")
        .OpType("DistributeBarrier")
        .IONum(1, 1)
        .Inputs({nullptr, nullptr, params, addresses, sizes, nullptr, nullptr})
        .Build();
}
} // namespace

extern "C" void* dlsym(void* handle, const char* name)
{
    static auto original = reinterpret_cast<decltype(&dlsym)>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5"));
    if (!State().active) {
        return original(handle, name);
    }
    if (std::strcmp(name, "BarrierCheckGraphSupportForArch") == 0) {
        return State().symbolAvailable ? reinterpret_cast<void*>(&MockGraphSupport) : nullptr;
    }
    if (std::strcmp(name, "aclnnDistributeBarrierV2GetWorkspaceSize") == 0) {
        return State().workspaceSymbolAvailable ? reinterpret_cast<void*>(&MockWorkspace) : nullptr;
    }
    if (std::strcmp(name, "aclnnDistributeBarrierV2") == 0) {
        return reinterpret_cast<void*>(&MockLaunch);
    }
    if (std::strcmp(name, "ResetCacheThreadLocal") == 0) {
        return reinterpret_cast<void*>(&MockResetCache);
    }
    if (std::strcmp(name, "aclCreateTensor") == 0) {
        return reinterpret_cast<void*>(&MockCreateTensor);
    }
    if (std::strcmp(name, "aclDestroyTensor") == 0) {
        return reinterpret_cast<void*>(&MockDestroyTensor);
    }
    return original(handle, name);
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
        SetRtSocSpecNpuArch("3510");
        ASSERT_TRUE(static_cast<bool>(BarrierPass()));
        ASSERT_EQ(fe::PlatformInfoManager::GeInstance().InitializePlatformInfo(), 0U);
        graph_ = std::make_shared<ge::Graph>("barrier_graph_ut");
    }

    void TearDown() override
    {
        State() = BarrierGraphState{};
        SetRtSocSpecNpuArch("");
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
    auto node = AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    bool native = false;
    EXPECT_EQ(node.GetAttr("_barrier_native_graph", native), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(native);
    EXPECT_EQ(State().queries, 0U);
}

TEST_F(DistributeBarrierGraphPassTest, A5TargetIsUsedForQuery)
{
    auto node = AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    bool native = false;
    EXPECT_EQ(node.GetAttr("_barrier_native_graph", native), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(native);
    EXPECT_EQ(State().arch, 3510U);
    EXPECT_EQ(State().queries, 1U);
}

TEST_F(DistributeBarrierGraphPassTest, UninitializedCommDefersToFallback)
{
    State().support = BARRIER_GRAPH_DEFERRED;
    State().reason = "HCCL communication handle is unavailable";
    auto node = AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    bool native = true;
    EXPECT_EQ(node.GetAttr("_barrier_native_graph", native), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(native);
    bool forceUnknownShape = false;
    EXPECT_EQ(node.GetAttr("_force_unknown_shape", forceUnknownShape), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(forceUnknownShape);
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
    State().support = -1;
    AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_FAILED);
    EXPECT_NE(std::string(context_.GetErrorMessage().GetString()).find("invalid status=-1"), std::string::npos);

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

TEST_F(DistributeBarrierGraphPassTest, MissingSocDefersThenUsesCompilationPlatform)
{
    State().soc.clear();
    fe::OptionalInfos optional;
    optional.Init();
    optional.SetSocVersion("");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
    auto node = AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    bool native = true;
    EXPECT_EQ(node.GetAttr("_barrier_native_graph", native), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(native);
    bool forceUnknownShape = false;
    EXPECT_EQ(node.GetAttr("_force_unknown_shape", forceUnknownShape), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(forceUnknownShape);
    EXPECT_EQ(State().queries, 0U);

    graph_ = std::make_shared<ge::Graph>("compilation_platform");
    State().symbolAvailable = false;
    optional.SetSocVersion("Ascend910_9391");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
    node = AddBarrier(*graph_);
    EXPECT_EQ(BarrierPass()(graph_, context_), ge::GRAPH_SUCCESS);
    native = false;
    EXPECT_EQ(node.GetAttr("_barrier_native_graph", native), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(native);
    EXPECT_EQ(State().queries, 0U);
    optional.SetSocVersion("");
    fe::PlatformInfoManager::GeInstance().SetOptionalCompilationInfo(optional);
}

TEST_F(DistributeBarrierGraphPassTest, FallbackPrepareLaunchAndRelease)
{
    gert::Tensor tensor{};
    auto prepare = MakePrepareContext(tensor);
    ASSERT_NE(prepare.GetContext(), nullptr);
    EXPECT_EQ(ops::DistributeBarrierPrepareFunc(reinterpret_cast<gert::OpExecutePrepareContext*>(prepare.GetContext())),
              ge::GRAPH_SUCCESS);
    constexpr auto paramsIndex = static_cast<size_t>(gert::OpExecutePrepareOutputIndex::kParams);
    constexpr auto sizesIndex = static_cast<size_t>(gert::OpExecutePrepareOutputIndex::kWorkspaceSize);
    auto* params = prepare.GetContext()->GetOutput(paramsIndex)->GetValue<void*>();
    auto* sizes = prepare.GetContext()->GetOutput(sizesIndex)->GetPointer<gert::TypedContinuousVector<size_t>>();
    auto addresses = gert::ContinuousVector::Create<gert::TensorData*>(1);
    auto* addressVector = reinterpret_cast<gert::TypedContinuousVector<gert::TensorData*>*>(addresses.get());
    uint8_t buffer = 0;
    gert::TensorData workspace(&buffer);
    addressVector->SetSize(1);
    addressVector->MutableData()[0] = &workspace;
    auto launch = MakeLaunchContext(params, sizes, addressVector);
    EXPECT_EQ(ops::DistributeBarrierLaunchFunc(reinterpret_cast<gert::OpExecuteLaunchContext*>(launch.GetContext())),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().launchedWorkspace, &buffer);
    EXPECT_EQ(State().launchedBytes, State().workspaceBytes);
    prepare.GetContext()->GetOutput(paramsIndex)->Set(nullptr, nullptr);
    EXPECT_EQ(State().created, 1U);
    EXPECT_EQ(State().destroyed, State().created);
}

TEST_F(DistributeBarrierGraphPassTest, FallbackZeroWorkspaceAndMissingLaunchInputs)
{
    EXPECT_EQ(ops::DistributeBarrierLaunchFunc(nullptr), ge::GRAPH_FAILED);
    fallback::OpApiParams params;
    params.op_api_func = MockLaunch;
    auto storage = gert::ContinuousVector::Create<size_t>(1);
    auto* sizes = reinterpret_cast<gert::TypedContinuousVector<size_t>*>(storage.get());
    sizes->SetSize(1);
    sizes->MutableData()[0] = 0U;
    auto launch = MakeLaunchContext(&params, sizes, nullptr);
    auto* context = reinterpret_cast<gert::OpExecuteLaunchContext*>(launch.GetContext());
    EXPECT_EQ(ops::DistributeBarrierLaunchFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(State().launchedWorkspace, nullptr);
    EXPECT_EQ(State().launchedBytes, 0U);
    sizes->MutableData()[0] = 1U;
    EXPECT_EQ(ops::DistributeBarrierLaunchFunc(context), ge::GRAPH_FAILED);
    sizes->MutableData()[0] = 0U;
    State().launchStatus = 1;
    EXPECT_EQ(ops::DistributeBarrierLaunchFunc(context), ge::GRAPH_FAILED);
    auto missingParams = MakeLaunchContext(nullptr, sizes, nullptr);
    EXPECT_EQ(
        ops::DistributeBarrierLaunchFunc(reinterpret_cast<gert::OpExecuteLaunchContext*>(missingParams.GetContext())),
        ge::GRAPH_FAILED);
    auto missingSizes = MakeLaunchContext(&params, nullptr, nullptr);
    EXPECT_EQ(
        ops::DistributeBarrierLaunchFunc(reinterpret_cast<gert::OpExecuteLaunchContext*>(missingSizes.GetContext())),
        ge::GRAPH_FAILED);
}

TEST_F(DistributeBarrierGraphPassTest, FallbackPrepareFailuresReleaseConvertedTensors)
{
    gert::Tensor tensor{};
    State().prepareStatus = 1;
    auto failed = MakePrepareContext(tensor);
    EXPECT_EQ(ops::DistributeBarrierPrepareFunc(reinterpret_cast<gert::OpExecutePrepareContext*>(failed.GetContext())),
              ge::GRAPH_FAILED);
    EXPECT_EQ(State().created, State().destroyed);
    State().prepareStatus = 0;
    auto noCapacity = gert::ContinuousVector::Create<size_t>(0);
    constexpr auto sizesIndex = static_cast<size_t>(gert::OpExecutePrepareOutputIndex::kWorkspaceSize);
    failed.GetContext()->GetOutput(sizesIndex)->Set(noCapacity.get(), nullptr);
    EXPECT_EQ(ops::DistributeBarrierPrepareFunc(reinterpret_cast<gert::OpExecutePrepareContext*>(failed.GetContext())),
              ge::GRAPH_FAILED);
    EXPECT_EQ(State().created, State().destroyed);
    auto missingParams = MakePrepareContext(tensor);
    auto* kernel = missingParams.GetContext();
    constexpr auto paramsIndex = static_cast<size_t>(gert::OpExecutePrepareOutputIndex::kParams);
    auto*& output = kernel->context_.values[kernel->GetInputNum() + paramsIndex];
    auto* saved = output;
    output = nullptr;
    EXPECT_EQ(ops::DistributeBarrierPrepareFunc(reinterpret_cast<gert::OpExecutePrepareContext*>(kernel)),
              ge::GRAPH_FAILED);
    output = saved;
    EXPECT_EQ(State().created, State().destroyed);
    const auto count = State().created;
    State().workspaceSymbolAvailable = false;
    EXPECT_EQ(ops::DistributeBarrierPrepareFunc(reinterpret_cast<gert::OpExecutePrepareContext*>(kernel)),
              ge::GRAPH_FAILED);
    EXPECT_EQ(State().created, count);
}
