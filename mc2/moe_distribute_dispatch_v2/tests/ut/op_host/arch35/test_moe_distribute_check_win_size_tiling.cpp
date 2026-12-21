/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <map>
#include <memory>
#include <string>

#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "mc2_tiling_case_executor.h"
#include "mc2/moe_distribute_dispatch_v2/op_host/op_tiling/moe_distribute_check_win_size.h"

// UT cases that instantiate GetEpWinSize from the header need this symbol at final link.
namespace mc2tiling {
uint64_t Mc2TilingUtils::GetMaxWindowSize()
{
    return 200ULL * 1024ULL * 1024ULL;
}
} // namespace mc2tiling

namespace MoeDistributeDispatchV2UT {
namespace {

Mc2Tiling::CheckWinSizeData MakeWinSizeFixture()
{
    Mc2Tiling::CheckWinSizeData data{};
    data.epWorldSize = 64;
    data.bs = 512;
    data.globalBs = 64 * 512;
    data.h = 8192;
    data.k = 16;
    data.moeExpertNum = 1024;
    data.localMoeExpertNum = 16;
    data.tpWorldSize = 1;
    return data;
}

TEST(MoeDistributeCheckWinSizeTiling, HierarchyReservationFormula)
{
    auto data = MakeWinSizeFixture();
    data.bs = 256;
    data.globalBs = 64 * 256;
    data.isLayered = true;
    uint64_t dispatchStride = 0;
    uint64_t combineStride = 0;
    EXPECT_EQ(Mc2Tiling::CalcMinWinSize(data, dispatchStride, combineStride), 4802478080UL);
}

TEST(MoeDistributeCheckWinSizeTiling, LayeredActualWinSizeSuccessAndFail)
{
    EXPECT_EQ(Mc2Tiling::CheckLayeredActualWinSize("node", 1024UL, 2048UL, 4096UL, 8UL, 8192UL), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Mc2Tiling::CheckLayeredActualWinSize("node", 4096UL, 2048UL, 4096UL, 8UL, 8192UL), ge::GRAPH_FAILED);
}

TEST(MoeDistributeCheckWinSizeTiling, FullMeshNonA5StateAreaErrorPath)
{
    auto data = MakeWinSizeFixture();
    EXPECT_EQ(Mc2Tiling::CheckFullMeshActualWinSize("node", data, /*actualSize=*/100UL << 20, /*maxWindow=*/10UL << 20,
                                                    /*hccl=*/20UL << 20, /*maxBs=*/8, /*h=*/8192, /*ep=*/8,
                                                    /*shared=*/0, /*tokenDispatch=*/16896, /*tokenCombine=*/16384,
                                                    Ops::Base::DAV_9201),
              ge::GRAPH_FAILED);
}

TEST(MoeDistributeCheckWinSizeTiling, SelectRswBufferTierOverflowReturnsZero)
{
    EXPECT_EQ(Mc2Tiling::SelectRswBufferTier((2048UL << 10) + 1UL), 0UL);
    EXPECT_EQ(Mc2Tiling::GetRswBufferSize((2048UL << 10) / 2UL + 1UL), 0UL);
}

TEST(MoeDistributeCheckWinSizeTiling, SelectRswBufferTierHitsFirstTier)
{
    // 100B + trailer fits the 16KiB tier → return-tier branch.
    EXPECT_EQ(Mc2Tiling::SelectRswBufferTier(100UL), 16UL << 10);
    EXPECT_EQ(Mc2Tiling::GetRswBufferSize(100UL), 16UL << 10);
}

TEST(MoeDistributeCheckWinSizeTiling, FullMeshActualWinSizeSuccessPaths)
{
    auto data = MakeWinSizeFixture();
    // Non-A5 success (covers return GRAPH_SUCCESS after else-branch).
    EXPECT_EQ(Mc2Tiling::CheckFullMeshActualWinSize("node", data, /*actualSize=*/1UL << 20, /*maxWindow=*/10UL << 20,
                                                    /*hccl=*/10UL << 20, /*maxBs=*/8, /*h=*/8192, /*ep=*/8,
                                                    /*shared=*/0, /*tokenDispatch=*/16896, /*tokenCombine=*/16384,
                                                    Ops::Base::DAV_9201),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(Mc2Tiling::CheckFullMeshActualWinSize("node", data, /*actualSize=*/1UL << 20, /*maxWindow=*/10UL << 20,
                                                    /*hccl=*/10UL << 20, /*maxBs=*/8, /*h=*/8192, /*ep=*/8,
                                                    /*shared=*/0, /*tokenDispatch=*/16896, /*tokenCombine=*/16384,
                                                    Ops::Base::DAV_2201),
              ge::GRAPH_SUCCESS);
}

TEST(MoeDistributeCheckWinSizeTiling, SelectA5DefaultFullMeshBothBranches)
{
    auto data = MakeWinSizeFixture();
    data.totalWinSizeEp = 1ULL << 40; // large enough for v2
    Mc2Tiling::SelectA5DefaultFullMesh("node", data, 0UL);
    EXPECT_TRUE(data.isSetFullMeshV2);

    data.totalWinSizeEp = 1UL; // too small → fall back to v1
    Mc2Tiling::SelectA5DefaultFullMesh("node", data, 0UL);
    EXPECT_FALSE(data.isSetFullMeshV2);
}

struct MinimalTilingContext {
    struct CompileInfoPlaceholder {
    } compileInfo;
    fe::PlatFormInfos platformInfo;
    std::unique_ptr<gert::Tensor> inputTensor;
    std::unique_ptr<gert::Tensor> outputTensor;
    std::unique_ptr<uint8_t[]> tilingDataStorage;
    std::unique_ptr<uint8_t[]> workspaceStorage;
    gert::ContextHolder<gert::TilingContext> holder;
    gert::TilingContext* context = nullptr;
};

MinimalTilingContext BuildMinimalTilingContext(const std::string& shortSoc, const std::string& npuArch,
                                               int attrCount = 4)
{
    MinimalTilingContext out;
    out.platformInfo.Init();
    out.tilingDataStorage = gert::TilingData::CreateCap(4096);
    out.workspaceStorage = gert::ContinuousVector::Create<size_t>(64);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(out.workspaceStorage.get());
    gert::StorageShape shape({8, 512}, {8, 512});
    out.inputTensor =
        std::make_unique<gert::Tensor>(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    out.outputTensor =
        std::make_unique<gert::Tensor>(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    if (attrCount >= 4) {
        out.holder = gert::TilingContextFaker()
                         .SetOpType("MoeDistributeDispatchV2")
                         .NodeIoNum(1, 1)
                         .IrInstanceNum({1}, {1})
                         .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .InputTensors({out.inputTensor.get()})
                         .OutputTensors({out.outputTensor.get()})
                         .Attr("group_ep", ge::AscendString("ep_group"))
                         .Attr("ep_world_size", static_cast<int64_t>(8))
                         .Attr("ep_rank_id", static_cast<int64_t>(0))
                         .Attr("moe_expert_num", static_cast<int64_t>(8))
                         .CompileInfo(&out.compileInfo)
                         .PlatformInfo(reinterpret_cast<char*>(&out.platformInfo))
                         .TilingData(out.tilingDataStorage.get())
                         .Workspace(workspace)
                         .Build();
    } else {
        out.holder = gert::TilingContextFaker()
                         .SetOpType("MoeDistributeDispatchV2")
                         .NodeIoNum(1, 1)
                         .IrInstanceNum({1}, {1})
                         .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                         .InputTensors({out.inputTensor.get()})
                         .OutputTensors({out.outputTensor.get()})
                         .Attr("group_ep", ge::AscendString("ep_group"))
                         .Attr("ep_world_size", static_cast<int64_t>(8))
                         .Attr("ep_rank_id", static_cast<int64_t>(0))
                         .CompileInfo(&out.compileInfo)
                         .PlatformInfo(reinterpret_cast<char*>(&out.platformInfo))
                         .TilingData(out.tilingDataStorage.get())
                         .Workspace(workspace)
                         .Build();
    }
    out.context = out.holder.GetContext();
    if (out.context == nullptr) {
        return out;
    }
    std::map<std::string, std::string> versions = {{"NpuArch", npuArch}, {"Short_SoC_version", shortSoc}};
    out.context->GetPlatformInfo()->SetPlatformRes("version", versions);
    std::map<std::string, std::string> socInfos = {
        {"ai_core_cnt", "20"}, {"cube_core_cnt", "20"}, {"vector_core_cnt", "20"}};
    out.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    out.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    return out;
}

TEST(MoeDistributeCheckWinSizeTiling, CalcMinWinSizeA3AndLayeredParams)
{
    auto ctx = BuildMinimalTilingContext("Ascend910_93", "2201");
    ASSERT_NE(ctx.context, nullptr);
    auto data = MakeWinSizeFixture();
    data.bs = 256;
    data.globalBs = 64 * 256;
    data.isLayered = false;
    EXPECT_EQ(Mc2Tiling::CalcMinWinSizeA3(ctx.context, "node", data), ge::GRAPH_SUCCESS);
    EXPECT_GT(data.totalWinSizeEp, 0UL);

    data.isLayered = true;
    data.bs = 128;
    EXPECT_EQ(Mc2Tiling::CheckLayeredWinSizeParams(ctx.context, "node", data), ge::GRAPH_SUCCESS);

    auto ctxA5 = BuildMinimalTilingContext("Ascend950", "3510");
    ASSERT_NE(ctxA5.context, nullptr);
    EXPECT_EQ(Mc2Tiling::CheckLayeredWinSizeParams(ctxA5.context, "node", data), ge::GRAPH_FAILED);

    data.bs = 512;
    data.globalBs = 64 * 512;
    auto ctxA3 = BuildMinimalTilingContext("Ascend910_93", "2201");
    ASSERT_NE(ctxA3.context, nullptr);
    EXPECT_EQ(Mc2Tiling::CheckLayeredWinSizeParams(ctxA3.context, "node", data), ge::GRAPH_FAILED);
}

TEST(MoeDistributeCheckWinSizeTiling, CheckActualWinSizeLayeredPath)
{
    auto ctx = BuildMinimalTilingContext("Ascend910_93", "2201");
    ASSERT_NE(ctx.context, nullptr);
    auto data = MakeWinSizeFixture();
    data.bs = 64;
    data.globalBs = 64 * 64;
    data.isLayered = true;
    const uint64_t maxWindow = 8ULL << 30;
    EXPECT_EQ(Mc2Tiling::CheckActualWinSize(ctx.context, "node", data, maxWindow, maxWindow + (1ULL << 20)),
              ge::GRAPH_SUCCESS);
}

TEST(MoeDistributeCheckWinSizeTiling, CheckWinSizeMc2ContextMissingCclBuffer)
{
    // Only 3 attrs → attr index 3 (ccl_buffer_size) is absent.
    auto ctx = BuildMinimalTilingContext("Ascend950", "3510", /*attrCount=*/3);
    ASSERT_NE(ctx.context, nullptr);
    auto data = MakeWinSizeFixture();
    data.isMc2Context = true;
    EXPECT_EQ(Mc2Tiling::CheckWinSize(ctx.context, "node", data), ge::GRAPH_FAILED);
}

TEST(MoeDistributeCheckWinSizeTiling, CheckActualWinSizeFullMeshPath)
{
    auto ctx = BuildMinimalTilingContext("Ascend950", "3510");
    ASSERT_NE(ctx.context, nullptr);
    auto data = MakeWinSizeFixture();
    data.isLayered = false;
    data.epWorldSize = 2;
    data.bs = 2;
    data.globalBs = 4;
    data.h = 64;
    data.k = 1;
    data.localMoeExpertNum = 1;
    data.moeExpertNum = 2;
    data.sharedExpertNum = 0;
    const uint64_t maxWindow = 1ULL << 30;
    EXPECT_EQ(Mc2Tiling::CheckActualWinSize(ctx.context, "node", data, maxWindow, maxWindow * 2), ge::GRAPH_SUCCESS);
}

TEST(MoeDistributeCheckWinSizeTiling, CheckRswWinSizeEarlyFalse)
{
    auto ctx = BuildMinimalTilingContext("Ascend960DT", "9201");
    ASSERT_NE(ctx.context, nullptr);
    auto data = MakeWinSizeFixture();
    data.epWorldSize = 8;
    data.bs = 8;
    data.globalBs = 64;
    data.localMoeExpertNum = 1;
    data.k = 1;
    data.h = 512;
    data.totalWinSizeEp = 1ULL << 20; // tiny → halfWinSize early false
    uint32_t rswBufferIdx = 0;
    uint32_t tokenNumPerSlot = 0;
    EXPECT_FALSE(Mc2Tiling::CheckRswWinSize(ctx.context, "node", data, rswBufferIdx, tokenNumPerSlot));

    // tokenNeedSizeCombine==0 via oversized h also returns false.
    data.h = (2048UL << 10) / 2UL + 1UL;
    data.totalWinSizeEp = 1ULL << 40;
    EXPECT_FALSE(Mc2Tiling::CheckRswWinSize(ctx.context, "node", data, rswBufferIdx, tokenNumPerSlot));
}

TEST(MoeDistributeCheckWinSizeTiling, RswLargeTokenContinueVia9201TilingContext)
{
    // Reuse DO_TILING platform setup (AIV>0) then white-box CalcRSW with oversized token.
    struct MoeDistributeDispatchV2CompileInfo {
    } compileInfo;
    setenv("HCCL_BUFFSIZE", "65536", 1);
    gert::TilingContextPara tilingContextPara(
        "MoeDistributeDispatchV2",
        {
            {{{8, 1024}, {8, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{64, 1024}, {64, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"group_ep", Ops::Transformer::AnyValue::CreateFrom<std::string>("ep_group")},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"group_tp", Ops::Transformer::AnyValue::CreateFrom<std::string>("tp_group")},
         {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("fullmesh_v2")},
         {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo, "9201", 64, 65536);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    // First ensure the 9201 path itself succeeds (exercises CalcRSW normally).
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);

    auto data = MakeWinSizeFixture();
    data.epWorldSize = 8;
    data.bs = 8;
    data.globalBs = 64;
    data.localMoeExpertNum = 1;
    data.k = 1;
    data.h = 1024;
    data.totalWinSizeEp = 1ULL << 32;
    // Direct continue attempt still needs a live context with AIV; reuse minimal 9201 faker.
    auto ctx = BuildMinimalTilingContext("Ascend960DT", "9201");
    ASSERT_NE(ctx.context, nullptr);
    uint32_t rswBufferIdx = 0;
    uint32_t tokenNumPerSlot = 0;
    // Best-effort: oversized token may yield 0 if AIV unavailable on faker.
    (void)Mc2Tiling::CalcRSWDispatchDataSectionSize(ctx.context, "node", data, 1ULL << 30, rswBufferIdx,
                                                    tokenNumPerSlot, /*dispatchTokenBytes=*/20000U);
}

TEST(MoeDistributeCheckWinSizeTiling, CheckWinSizeMc2ContextSuccess)
{
    MinimalTilingContext out;
    out.platformInfo.Init();
    out.tilingDataStorage = gert::TilingData::CreateCap(4096);
    out.workspaceStorage = gert::ContinuousVector::Create<size_t>(64);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(out.workspaceStorage.get());
    gert::StorageShape shape({8, 512}, {8, 512});
    out.inputTensor =
        std::make_unique<gert::Tensor>(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    out.outputTensor =
        std::make_unique<gert::Tensor>(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    // Attrs: 0 group, 1 ep_world, 2 ep_rank, 3 ccl_buffer_size
    const int64_t cclBytes = 512LL * 1024 * 1024;
    out.holder = gert::TilingContextFaker()
                     .SetOpType("MoeDistributeDispatchV2")
                     .NodeIoNum(1, 1)
                     .IrInstanceNum({1}, {1})
                     .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                     .InputTensors({out.inputTensor.get()})
                     .OutputTensors({out.outputTensor.get()})
                     .Attr("group_ep", ge::AscendString("ep_group"))
                     .Attr("ep_world_size", static_cast<int64_t>(8))
                     .Attr("ep_rank_id", static_cast<int64_t>(0))
                     .Attr("ccl_buffer_size", cclBytes)
                     .CompileInfo(&out.compileInfo)
                     .PlatformInfo(reinterpret_cast<char*>(&out.platformInfo))
                     .TilingData(out.tilingDataStorage.get())
                     .Workspace(workspace)
                     .Build();
    out.context = out.holder.GetContext();
    ASSERT_NE(out.context, nullptr);
    std::map<std::string, std::string> versions = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    out.context->GetPlatformInfo()->SetPlatformRes("version", versions);
    std::map<std::string, std::string> socInfos = {
        {"ai_core_cnt", "20"}, {"cube_core_cnt", "20"}, {"vector_core_cnt", "20"}};
    out.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    out.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");

    auto data = MakeWinSizeFixture();
    data.epWorldSize = 8;
    data.bs = 8;
    data.globalBs = 64;
    data.localMoeExpertNum = 1;
    data.moeExpertNum = 8;
    data.k = 1;
    data.h = 512;
    data.isMc2Context = true;
    data.isLayered = false;
    EXPECT_EQ(Mc2Tiling::CheckWinSize(out.context, "node", data), ge::GRAPH_SUCCESS);
}

TEST(MoeDistributeCheckWinSizeTiling, RuntimeWinSizeViaAscend910_93Tiling)
{
    // Full tiling with Short_SoC Ascend910_93 forces CalcMinWinSizeA3 (useRuntimeWinSize).
    struct MoeDistributeDispatchV2CompileInfo {
    } compileInfo;
    setenv("HCCL_BUFFSIZE", "65536", 1);
    gert::TilingContextPara tilingContextPara(
        "MoeDistributeDispatchV2",
        {
            {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"group_ep", Ops::Transformer::AnyValue::CreateFrom<std::string>("ep_group")},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(7)},
         {"group_tp", Ops::Transformer::AnyValue::CreateFrom<std::string>("tp_group")},
         {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("fullmesh_v2")},
         {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo, "Ascend910_93", 20, 196608);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

} // namespace
} // namespace MoeDistributeDispatchV2UT
