/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <gtest/gtest.h>
#include "../../../op_host/moe_init_routing_v2_tiling.h"
#include "../../../op_host/moe_init_routing_v2_tiling_util.h"
#include "../../../op_kernel/arch35/moe_init_routing_v2_arch35_tiling_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "platform/platform_infos_def.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include <nlohmann/json.hpp>
#include <map>

using namespace std;

namespace {
// gert::OpTilingContextBuilder::Build() 在 CompileInfo 为空时返回空 context，此处传入非空占位指针
int64_t dummyCompileInfo = 0;

void InitParsePlatformInfo(fe::PlatFormInfos& platformInfo)
{
    platformInfo.Init();
    const char* compileJson =
        R"({"hardware_info": {"UB_SIZE": 262144, "CORE_NUM": 64, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "BT_SIZE": 0, "load3d_constraints": "1", "socVersion":"Ascend910B"}})";
    nlohmann::json compileInfoJson = nlohmann::json::parse(compileJson);
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    socInfos["ai_core_cnt"] = to_string(compileInfoJson["hardware_info"]["CORE_NUM"].get<uint32_t>());
    socInfos["l2_size"] = to_string(compileInfoJson["hardware_info"]["L2_SIZE"].get<uint32_t>());
    socInfos["core_type_list"] = "AICore";
    aicoreSpec["ub_size"] = to_string(compileInfoJson["hardware_info"]["UB_SIZE"].get<uint32_t>());
    aicoreSpec["l1_size"] = to_string(compileInfoJson["hardware_info"]["L1_SIZE"].get<uint32_t>());
    map<string, string> versions = {{"NpuArch", "2201"}, {"Short_SoC_version", "Ascend910B"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("version", versions);
}
} // namespace

class MoeInitRoutingV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeInitRoutingV2Tiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeInitRoutingV2Tiling TearDown" << std::endl;
    }
};

// 单核+drop
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_01)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 30}, {8, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 6}, {8, 6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 6, 30}, {8, 6, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);
    uint64_t expectTilingKey = 10011;
    string expectTilingData = "64 8 30 6 6 8 1 0 1 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 0 0 48 "
                              "0 1 1 1 1 1 1 1 1 30 30 1 0 48 48 1 1 1 1 1 1 1 1 30 30 1 0 ";
    std::vector<size_t> expectWorkspaces = {16779264};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 单核+非drop
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_perf)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 30}, {8, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 6}, {8, 6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{48, 30}, {48, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);
    uint64_t expectTilingKey = 20000;
    string expectTilingData = "64 8 30 6 6 8 0 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 0 0 48 "
                              "0 1 1 1 1 1 1 1 1 30 30 1 0 48 48 1 1 1 1 1 1 1 1 30 30 1 0 ";
    std::vector<size_t> expectWorkspaces = {16779264};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 单核++dropless  11000
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_one_core_dropless)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{80, 3000}, {80, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{80, 60}, {80, 60}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 3000}, {8, 3000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4800, 3000}, {4800, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4800}, {4800}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);

    uint64_t expectTilingKey = 20000;
    string expectTilingData =
        "64 80 3000 60 6 8 0 1 0 1 4800 1 4800 4800 4800 1 4800 4800 8160 0 2040 64 0 75 75 75 75 75 75 0 0 0 0 0 0 64 "
        "0 75 75 75 75 75 75 1 1 3000 3000 1 0 64 4800 75 75 75 75 75 75 1 1 3000 3000 1 0 ";
    std::vector<size_t> expectWorkspaces = {16931328};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// // 多核+静态quant+drop  10110
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_muticore_drop)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 3000}, {320, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 3000}, {32, 200, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);

    uint64_t expectTilingKey = 10012;
    string expectTilingData =
        "64 320 3000 56 200 32 1 0 1 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 280 0 0 "
        "0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 0 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 0 ";
    std::vector<size_t> expectWorkspaces = {17351168};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// // 多核+静态quant+dropless  10110
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_muticore_dropless)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 3000}, {320, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{17920, 3000}, {17920, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);

    uint64_t expectTilingKey = 10002;
    string expectTilingData =
        "64 320 3000 56 200 32 0 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 280 0 0 "
        "0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 0 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 0 ";
    std::vector<size_t> expectWorkspaces = {17351168};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_error_expert_id)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 3000}, {320, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{17920, 3000}, {17920, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_error_token)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{17920, 3000}, {17920, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_util_print_shape)
{
    gert::Shape emptyShape;
    EXPECT_EQ(optiling::PrintShape(emptyShape), "[]");

    gert::Shape shape1({8});
    EXPECT_EQ(optiling::PrintShape(shape1), "[8]");

    gert::Shape shape2({8, 30});
    EXPECT_EQ(optiling::PrintShape(shape2), "[8, 30]");
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_util_print_tensor_desc_null)
{
    EXPECT_EQ(optiling::PrintTensorDesc(nullptr, nullptr), "nil ");
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_util_print_tiling_context)
{
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto faker = gert::TilingContextFaker();

    std::vector<std::unique_ptr<gert::Tensor>> keepAlive;
    std::vector<gert::Tensor*> inputs;
    std::vector<gert::Tensor*> outputs;

    gert::StorageShape inShape0({8, 30}, {8, 30});
    auto inT0 = std::make_unique<gert::Tensor>(
        inShape0, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    inputs.push_back(inT0.get());
    keepAlive.push_back(std::move(inT0));

    gert::StorageShape inShape1({8, 6}, {8, 6});
    auto inT1 = std::make_unique<gert::Tensor>(
        inShape1, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    inputs.push_back(inT1.get());
    keepAlive.push_back(std::move(inT1));

    gert::StorageShape outShape0({8, 6, 30}, {8, 6, 30});
    auto outT0 = std::make_unique<gert::Tensor>(
        outShape0, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    outputs.push_back(outT0.get());
    keepAlive.push_back(std::move(outT0));

    gert::StorageShape outShape1({48}, {48});
    auto outT1 = std::make_unique<gert::Tensor>(
        outShape1, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    outputs.push_back(outT1.get());
    keepAlive.push_back(std::move(outT1));

    auto holder = faker.SetOpType("MoeInitRoutingV2")
                      .IrInstanceNum({1, 1}, {1, 1})
                      .InputTensors(inputs)
                      .OutputTensors(outputs)
                      .CompileInfo(&dummyCompileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext();
    ASSERT_NE(ctx, nullptr);

    std::string result = optiling::PrintTilingContext(ctx);
    EXPECT_FALSE(result.empty());

    auto* shape0 = ctx->GetInputShape(0);
    auto* desc0 = ctx->GetInputDesc(0);
    ASSERT_NE(shape0, nullptr);
    ASSERT_NE(desc0, nullptr);
    std::string tdResult = optiling::PrintTensorDesc(shape0, desc0);
    EXPECT_FALSE(tdResult.empty());
    EXPECT_NE(tdResult, "nil ");
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_rejects_negative_active_num_1d)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{48, 30}, {48, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{47, 30}, {47, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_expert_idx_int64)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 30}, {8, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 6}, {8, 6}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{48, 30}, {48, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_drop_multicore)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 3000}, {320, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 3000}, {32, 200, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_large_cols_drop_pad)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 20000}, {320, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 20000}, {32, 200, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_310p_dropless)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 32}, {8, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 6}, {8, 6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{48, 32}, {48, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend310P");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_vms_middle_multicore)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{640, 3000}, {640, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{640, 56}, {640, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 3000}, {32, 200, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{35840}, {35840}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_small_ub_large_cols)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 20000}, {320, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 20000}, {32, 200, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo, "Ascend910B", 64, 8192);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_310p_small_ub_dropless)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 32}, {320, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{17920, 32}, {17920, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend310P", 64, 8192);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_zero_total_length)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 30}, {8, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 0}, {8, 0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 6, 30}, {8, 6, 30}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_zero_cols)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 0}, {8, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 6}, {8, 6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{48, 0}, {48, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{48}, {48}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_small_ub_medium_cols)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 8000}, {320, 8000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 8000}, {32, 200, 8000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo, "Ascend910B", 64, 8192);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_zero_aiv_multicore)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{320, 3000}, {320, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{320, 56}, {320, 56}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 200, 3000}, {32, 200, 3000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17920}, {17920}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(200)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo, "Ascend910B", 0, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// 小 UB + 大 cols + 小 perCoreRows：Tiling4SrcToDstCapacityCompute L719 分支
TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_small_ub_large_cols_small_percore)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{64, 20000}, {64, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64, 10}, {64, 10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 6, 20000}, {8, 6, 20000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{640}, {640}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &dummyCompileInfo, "Ascend910B", 64, 8192);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_parse_success)
{
    optiling::MoeInitRoutingV2CompileInfo compileInfo = {0, 0};
    fe::PlatFormInfos platformInfo;
    InitParsePlatformInfo(platformInfo);
    const char* compileJson =
        R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion":"Ascend910B"}})";

    gert::OpTilingParseContextBuilder builder;
    auto holder = builder.OpType(ge::AscendString("MoeInitRoutingV2"))
                      .OpName(ge::AscendString("MoeInitRoutingV2"))
                      .IOInstanceNum({1, 1, 1}, {1, 1, 1, 1})
                      .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompiledJson(compileJson)
                      .CompiledInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .Build();
    auto* parseContext = holder.GetContext();
    ASSERT_NE(parseContext, nullptr);

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeInitRoutingV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    EXPECT_GT(compileInfo.aivNum, 0);
    EXPECT_GT(compileInfo.ubSize, 0);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_scatter_mode)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{64, 16}, {64, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64, 2}, {64, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{128, 16}, {128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_rejects_negative_active_num_2d)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{1, 16}, {1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{0, 16}, {0, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_scatter_small_data)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_910b_large_cols_else_branch)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 131072}, {8, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 1}, {8, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 131072}, {8, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

namespace {
void CheckRegbaseActiveNum(int64_t activeNum, int64_t outputRows, ge::graphStatus expectedStatus, bool dropPad = false)
{
    gert::StorageShape outputStorageShape;
    auto& outputShape = outputStorageShape.MutableOriginShape();
    outputShape.SetDimNum(dropPad ? 3 : 2);
    outputShape.SetDim(0, dropPad ? 8 : outputRows);
    outputShape.SetDim(1, dropPad ? 2 : 16);
    if (dropPad) {
        outputShape.SetDim(2, 16);
    }
    outputStorageShape.MutableStorageShape() = outputShape;
    gert::TilingContextPara para(
        "MoeInitRoutingV2",
        {{{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::TensorDescription(outputStorageShape, ge::DT_FLOAT16, ge::FORMAT_ND),
         {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(activeNum)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dropPad ? 1 : 0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(para, expectedStatus, std::numeric_limits<uint64_t>::max(), "", {});
}
} // namespace

TEST_F(MoeInitRoutingV2Tiling, regbase_rejects_negative_active_num_boundaries)
{
    CheckRegbaseActiveNum(-1, 7, ge::GRAPH_FAILED);
    CheckRegbaseActiveNum(-8, 0, ge::GRAPH_FAILED);
    CheckRegbaseActiveNum(-9, 0, ge::GRAPH_FAILED);
    CheckRegbaseActiveNum(std::numeric_limits<int64_t>::min(), 0, ge::GRAPH_FAILED);
}

TEST_F(MoeInitRoutingV2Tiling, regbase_preserves_nonnegative_active_num)
{
    CheckRegbaseActiveNum(0, 8, ge::GRAPH_SUCCESS);
    CheckRegbaseActiveNum(2, 2, ge::GRAPH_SUCCESS);
    CheckRegbaseActiveNum(99, 8, ge::GRAPH_SUCCESS);
}

TEST_F(MoeInitRoutingV2Tiling, regbase_rejects_negative_active_num_in_drop_pad)
{
    CheckRegbaseActiveNum(-1, 0, ge::GRAPH_FAILED, true);
}

namespace {
void CheckRegbaseSortUbBudget(int64_t elements, uint64_t rawUbSize, ge::DataType indexDtype = ge::DT_INT64)
{
    gert::TilingContextPara para(
        "MoeInitRoutingV2",
        {{{{elements, 32}, {elements, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{elements, 1}, {elements, 1}}, indexDtype, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{elements, 32}, {elements, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{elements}, {elements}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950", 64, rawUbSize);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_GE(info.tilingDataSize, sizeof(MoeInitRoutingV2Arch35TilingData));
    MoeInitRoutingV2Arch35TilingData tiling;
    std::memcpy(&tiling, info.tilingData.get(), sizeof(tiling));
    const auto& vbs = tiling.vbsComputeParamsOp;
    const int64_t budget = static_cast<int64_t>(rawUbSize) - 40960;
    const int64_t mergeElements = tiling.sortOutComputeParamsOp.oneLoopMaxElements * 4;
    EXPECT_EQ(info.tilingKey, elements <= vbs.oneLoopMaxElements ? 11001 : 11002);
    if (indexDtype == ge::DT_INT64) {
        // 直接断言显式的缓冲区需求，不依赖 Host 的容量公式
        EXPECT_LE(vbs.oneLoopMaxElements * 36, budget);
        EXPECT_LE(mergeElements * 36, budget);
        EXPECT_LE(vbs.perCorePerLoopElements, vbs.oneLoopMaxElements);
        EXPECT_LE(vbs.lastCorePerLoopElements, vbs.oneLoopMaxElements);
        EXPECT_LE(std::max(mergeElements, vbs.perCorePerLoopElements) * 36, budget);
        EXPECT_LE(std::max(mergeElements, vbs.lastCorePerLoopElements) * 36, budget);
        EXPECT_LE(vbs.lastCoreLastLoopElements, vbs.lastCorePerLoopElements);
        EXPECT_GT(vbs.lastCoreLastLoopElements, 0);
    } else {
        EXPECT_EQ(tiling.sortOutComputeParamsOp.oneLoopMaxElements, 2048);
        EXPECT_EQ(vbs.oneLoopMaxElements, std::min(budget / 32 / 32 * 32, int64_t{8160}));
    }
}
} // namespace

TEST_F(MoeInitRoutingV2Tiling, int64_sort_ub_single_core_boundary)
{
    CheckRegbaseSortUbBudget(6144, 262144);
    CheckRegbaseSortUbBudget(6145, 262144);
    CheckRegbaseSortUbBudget(6400, 262144);
}

TEST_F(MoeInitRoutingV2Tiling, int64_sort_ub_four_way_merge)
{
    CheckRegbaseSortUbBudget(65536, 253952);
    CheckRegbaseSortUbBudget(65536, 262144);
    CheckRegbaseSortUbBudget(65536, 524288);
}

TEST_F(MoeInitRoutingV2Tiling, int64_sort_ub_tail_core_loop_boundary)
{
    CheckRegbaseSortUbBudget(64 * 6144 + 1, 262144);
}

TEST_F(MoeInitRoutingV2Tiling, int32_sort_ub_tiling_unchanged)
{
    CheckRegbaseSortUbBudget(6400, 262144, ge::DT_INT32);
    CheckRegbaseSortUbBudget(65536, 262144, ge::DT_INT32);
}

namespace {
bool GetRegbaseGatherTiling(int64_t rows, int64_t cols, int64_t topK, MoeInitRoutingV2Arch35TilingData& tiling)
{
    const int64_t elements = rows * topK;
    gert::TilingContextPara para(
        "MoeInitRoutingV2",
        {{{{rows, cols}, {rows, cols}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{rows, topK}, {rows, topK}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{elements, cols}, {elements, cols}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{elements}, {elements}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950", 64, 262144);
    TilingInfo info;
    if (!ExecuteTiling(para, info) || info.tilingDataSize < sizeof(tiling)) {
        return false;
    }
    std::memcpy(&tiling, info.tilingData.get(), sizeof(tiling));
    return true;
}
} // namespace

TEST_F(MoeInitRoutingV2Tiling, gather_full_column_tail_is_not_zero)
{
    MoeInitRoutingV2Arch35TilingData tiling;
    ASSERT_TRUE(GetRegbaseGatherTiling(8, 55232, 1, tiling));
    const auto& gather = tiling.gatherOutComputeParamsOp;
    EXPECT_EQ(gather.scatterMode, 0);
    EXPECT_EQ(gather.colLoops, 2);
    EXPECT_EQ(gather.perLoopCols, 27616);
    EXPECT_EQ(gather.lastLoopCols, 27616);
}

TEST_F(MoeInitRoutingV2Tiling, gather_partial_and_single_column_tails_unchanged)
{
    MoeInitRoutingV2Arch35TilingData tiling;
    ASSERT_TRUE(GetRegbaseGatherTiling(8, 55240, 1, tiling));
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.colLoops, 3);
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.lastLoopCols, 8);
    ASSERT_TRUE(GetRegbaseGatherTiling(8, 20000, 1, tiling));
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.colLoops, 1);
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.lastLoopCols, 20000);
}

TEST_F(MoeInitRoutingV2Tiling, gather_full_row_tails_are_not_zero)
{
    MoeInitRoutingV2Arch35TilingData tiling;
    ASSERT_TRUE(GetRegbaseGatherTiling(441344, 32, 8, tiling));
    const auto& gather = tiling.gatherOutComputeParamsOp;
    EXPECT_EQ(gather.scatterMode, 0);
    EXPECT_EQ(gather.perCoreRows, 55168);
    EXPECT_EQ(gather.perCoreLoops, 2);
    EXPECT_EQ(gather.perCoreLastLoopRows, 27584);
    EXPECT_EQ(gather.lastCoreLoops, 2);
    EXPECT_EQ(gather.lastCoreLastLoopRows, 27584);
}

TEST_F(MoeInitRoutingV2Tiling, gather_last_core_full_tail_with_partial_regular_core)
{
    MoeInitRoutingV2Arch35TilingData tiling;
    ASSERT_TRUE(GetRegbaseGatherTiling(441407, 32, 8, tiling));
    const auto& gather = tiling.gatherOutComputeParamsOp;
    EXPECT_EQ(gather.perCoreRows, 55176);
    EXPECT_EQ(gather.perCoreLoops, 3);
    EXPECT_EQ(gather.perCoreLastLoopRows, 8);
    EXPECT_EQ(gather.lastCoreRows, 55168);
    EXPECT_EQ(gather.lastCoreLoops, 2);
    EXPECT_EQ(gather.lastCoreLastLoopRows, 27584);
}

// 边界预算：按 moe_v2_gather_out_for_simt.h Init 的实际分配核算 kernel UB 总量（activation 深度 2 或 4，索引
// 2×(perLoopRows+1)）
TEST_F(MoeInitRoutingV2Tiling, gather_simt_total_ub_within_budget)
{
    const int64_t ubBudget = 262144 - 40960;
    auto alignBytes = [](int64_t n) { return (n + 31) / 32 * 32; };
    auto kernelTotalUb = [&alignBytes](const MoeV2Arch35GatherOutComputeTilingData& g, int64_t cols) {
        int64_t actBufNum = g.perLoopCols > cols ? 4 : 2;
        int64_t act = actBufNum * alignBytes(std::min(g.perLoopCols, cols) * 4L);
        int64_t idx = 2 * alignBytes((g.perCorePerLoopRows + 1) * 4L);
        return act + idx;
    };
    {
        // 饱和列场景（host 预算贴满 UB）走 else 分支，activation 深度 2
        MoeInitRoutingV2Arch35TilingData tiling;
        ASSERT_TRUE(GetRegbaseGatherTiling(2048, 55232, 1, tiling));
        const auto& g = tiling.gatherOutComputeParamsOp;
        ASSERT_EQ(g.scatterMode, 0);
        EXPECT_EQ(g.perLoopCols, 27584);
        EXPECT_LE(kernelTotalUb(g, 55232), ubBudget);
    }
    {
        // 小列场景走 SIMT gather 第一分支（perLoopCols=2*cols），activation 深度 4；topK>6 使 scatter 模式不成立
        MoeInitRoutingV2Arch35TilingData tiling;
        ASSERT_TRUE(GetRegbaseGatherTiling(8, 32, 8, tiling));
        const auto& g = tiling.gatherOutComputeParamsOp;
        ASSERT_EQ(g.scatterMode, 0);
        EXPECT_GT(g.perLoopCols, 32);
        EXPECT_LE(kernelTotalUb(g, 32), ubBudget);
    }
}

TEST_F(MoeInitRoutingV2Tiling, scatter_path_preserved_after_gather_tail_fix)
{
    MoeInitRoutingV2Arch35TilingData tiling;
    ASSERT_TRUE(GetRegbaseGatherTiling(8, 32, 1, tiling));
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.scatterMode, 1);
    EXPECT_EQ(tiling.gatherOutComputeParamsOp.colLoops, 1);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_regbase_scatter_1d_expert_idx)
{
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

namespace {
// 950（regBase）下 numRows*k 超过 INT32 上限时索引输出无法表达，tiling 拒绝；该约束仅针对 950
void CheckNkOverInt32(const std::string& socVersion, ge::graphStatus expectedStatus)
{
    const int64_t numRows = 2147483648LL; // INT32_MAX + 1，k = 1 时 numRows*k 恰好越界
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{numRows, 32}, {numRows, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{numRows, 1}, {numRows, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{6, 32}, {6, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{numRows}, {numRows}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(6)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, socVersion);
    ExecuteTestCase(tilingContextPara, expectedStatus, std::numeric_limits<uint64_t>::max(), "", {});
}
} // namespace

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_rejects_nk_over_int32_on_regbase)
{
    CheckNkOverInt32("Ascend950", ge::GRAPH_FAILED);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_nk_over_int32_not_rejected_on_a2a3)
{
    CheckNkOverInt32("Ascend910B", ge::GRAPH_SUCCESS);
}

namespace {
// 950（regBase）下 Drop/Pad 的 expertNum*expertCapacity 超过 INT32 上限时槽位编号无法表达，tiling 拒绝；该约束仅针对
// 950
void CheckExpertNumCapacityOverInt32(const std::string& socVersion, ge::graphStatus expectedStatus)
{
    const int64_t expertNum = 2147483648LL; // INT32_MAX + 1，expertCapacity = 1 时乘积恰好越界
    gert::TilingContextPara tilingContextPara(
        "MoeInitRoutingV2",
        {
            {{{4, 32}, {4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{expertNum, 1, 32}, {expertNum, 1, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertNum)},
         {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &dummyCompileInfo, socVersion);
    ExecuteTestCase(tilingContextPara, expectedStatus, std::numeric_limits<uint64_t>::max(), "", {});
}
} // namespace

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_rejects_expert_num_capacity_over_int32_on_regbase)
{
    CheckExpertNumCapacityOverInt32("Ascend950", ge::GRAPH_FAILED);
}

TEST_F(MoeInitRoutingV2Tiling, moe_init_routing_v2_tiling_expert_num_capacity_over_int32_not_rejected_on_a2a3)
{
    CheckExpertNumCapacityOverInt32("Ascend910B", ge::GRAPH_SUCCESS);
}
