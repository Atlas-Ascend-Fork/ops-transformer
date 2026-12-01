/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_moe_distribute_dispatch_v3_tiling.cpp
 * \brief Arch35(A5) tiling UT。CMake 通过 test_*_tiling.cpp 收录源文件；场景与 arch22 对齐，soc 输入为 arch 串 3510。
 */

#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

#include "mc2_tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace MoeDistributeDispatchV3Arch35UT {

class MoeDistributeDispatchV3Arch35TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeDistributeDispatchV3Arch35TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeDistributeDispatchV3Arch35TilingTest TearDown" << std::endl;
    }
};

// 共享专家 + TP，与 arch22 Test0 参数一致，仅 soc 切换为 3510（走 A5 tiling）
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, Arch35_Test0_SharedExpertWithTp)
{
    struct MoeDistributeDispatchV3CompileInfo {};
    MoeDistributeDispatchV3CompileInfo compileInfo;
    uint64_t coreNum = 36;
    uint64_t ubSize = 256 * 1024;
    gert::TilingContextPara tilingContextPara(
        "MoeDistributeDispatchV3",
        {
            {{{1, 2052}, {1, 2052}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 7168}, {32, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{32, 8}, {32, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{576, 7168}, {576, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{576}, {576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32 * 8}, {32 * 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{288}, {288}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"group_ep", Ops::Transformer::AnyValue::CreateFrom<std::string>("ep_group")},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(288)},
         {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(256)},
         {"group_tp", Ops::Transformer::AnyValue::CreateFrom<std::string>("tp_group")},
         {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo, "3510", coreNum, ubSize);

    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

// 变体 shape，与 arch22 Test1 对齐
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, Arch35_Test1_SharedExpertWithTp_VariantShape)
{
    struct MoeDistributeDispatchV3CompileInfo {};
    MoeDistributeDispatchV3CompileInfo compileInfo;
    uint64_t coreNum = 36;
    uint64_t ubSize = 256 * 1024;
    gert::TilingContextPara tilingContextPara(
        "MoeDistributeDispatchV3",
        {
            {{{1, 2052}, {1, 2052}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{16, 7160}, {16, 7160}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{576, 7160}, {576, 7160}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{576}, {576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16 * 8}, {16 * 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{288}, {288}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"group_ep", Ops::Transformer::AnyValue::CreateFrom<std::string>("ep_group")},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(288)},
         {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(256)},
         {"group_tp", Ops::Transformer::AnyValue::CreateFrom<std::string>("tp_group")},
         {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(32)},
         {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        &compileInfo, "3510", coreNum, ubSize);

    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues);
}

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5DefaultFullMeshWindowBoundary)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    constexpr int64_t v2RequiredBytesK16 = 157687808; // 含双缓冲、状态区和 rank 偏移。
    constexpr int64_t extraCombineBytesPerExpert = 2 * 40 * 7680;
    constexpr int64_t v2RequiredBytesK17 = v2RequiredBytesK16 + extraCombineBytesPerExpert;
    auto run = [&](int64_t k, int64_t windowBytes, const char* commAlg, ge::graphStatus expectedStatus,
                   uint64_t expectedKey) {
        const int64_t maxRecvTokens = 320 * k;
        const int64_t assistElements = maxRecvTokens * 128;
        const std::vector<gert::TilingContextPara::TensorDescription> inputs = {
            {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{40, 3584}, {40, 3584}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{40, k}, {40, k}}, ge::DT_INT32, ge::FORMAT_ND},
        };
        const std::vector<gert::TilingContextPara::TensorDescription> outputs = {
            {{{maxRecvTokens, 3584}, {maxRecvTokens, 3584}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{maxRecvTokens}, {maxRecvTokens}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{assistElements}, {assistElements}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{28}, {28}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{224}, {224}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        };
        gert::TilingContextPara params(
            "MoeDistributeDispatchV3", inputs, outputs,
            {{"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
             {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(224)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(windowBytes)},
             {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
             {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(320)},
             {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>(commAlg)},
             {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_BF16)}},
            &compileInfo, "3510", 64, 256 * 1024);
        Mc2ExecuteTestCase(params, {{"rankNum", 8}}, expectedStatus, expectedKey);
    };
    run(16, v2RequiredBytesK16, "", ge::GRAPH_SUCCESS, 1056U);
    run(16, v2RequiredBytesK16 - 1, "", ge::GRAPH_SUCCESS, 1024U);
    run(16, v2RequiredBytesK16 - 1, "fullmesh_v2", ge::GRAPH_FAILED, 0U);
    run(16, v2RequiredBytesK16, "fullmesh_v1", ge::GRAPH_SUCCESS, 1024U);
    run(17, v2RequiredBytesK17, "", ge::GRAPH_SUCCESS, 1056U);
    run(17, v2RequiredBytesK17 - 1, "", ge::GRAPH_FAILED, 0U);
}

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, Arch35_TestTilingParse)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeDistributeDispatchV3");
    ASSERT_NE(opImpl, nullptr);
    auto tilingParseFunc = opImpl->tiling_parse;
    ASSERT_NE(tilingParseFunc, nullptr);
    auto ret = tilingParseFunc(nullptr);
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
}

} // namespace MoeDistributeDispatchV3Arch35UT
