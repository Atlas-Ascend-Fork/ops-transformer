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
#include "../../../../../common/op_kernel/mc2_kernel_context.h"
#include "../../../../../common/op_kernel/moe_a5_urma_support.h"
#include "../../../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_dispatch_v2_tiling.h"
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

constexpr size_t MOE_EXPERT_NUM_INDEX = 2;
constexpr size_t CCL_BUFFER_SIZE_INDEX = 3;
constexpr size_t GLOBAL_BS_INDEX = 10;

static std::vector<gert::TilingContextPara::OpAttr> MakeV3A5Attrs(int64_t quantMode, const char* commAlg,
                                                                  int64_t sharedExpertNum = 1,
                                                                  int64_t sharedExpertRankNum = 1)
{
    return {{"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(7)},
            {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64LL * 1024 * 1024)},
            {"tp_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"tp_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"expert_shard_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"shared_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(sharedExpertNum)},
            {"shared_expert_rank_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(sharedExpertRankNum)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantMode)},
            {"global_bs", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"expert_token_nums_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>(commAlg)},
            {"zero_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"copy_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"const_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}};
}

// 带 scales：命中 Helper::CheckScaleTensorDim(isScales=true) 静态量化 1D
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5StaticHif8OneDimScales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(1, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// 静态量化 2D scales
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5StaticInt8TwoDimScales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(1, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// 非静态量化 + 错误 scales 维数 → CheckScaleTensorDim 失败分支
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5NonStaticScalesBadDim)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(0, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// 静态量化 scales 三维非法
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5StaticScalesBad3Dim)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168, 1}, {8, 7168, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(1, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// —— 抬升 v2_tiling_arch35：量化 dtype / CheckQuantModeAndScales 分支 ——

// A5 上 HIF4_QUANT 应失败（CheckHif4QuantOnCurrentPlatform）
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5Hif4QuantRejectedOn3510)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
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
                                              MakeV3A5Attrs(6, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// MX_QUANT 成功路径 → CheckTensorDataTypeMxfp8
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5MxQuantE4M3Success)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{64, 224}, {64, 224}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(4, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// MX_QUANT + 错误提供 scales → CheckQuantModeAndScales
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5MxQuantWithScalesRejected)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{64, 224}, {64, 224}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(4, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// STATIC 缺 scales
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5StaticMissingScales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(1, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// NON_QUANT HIF8 + float scales → CheckTensorDataTypeNonQuant(isScales)
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5NonQuantHif8Scales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 56}, {8, 56}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(0, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// NON_QUANT HIF8 + 错误 scales dtype
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5NonQuantHif8BadScalesDtype)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(0, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// NON_QUANT FP8 缺 scales
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5NonQuantFp8MissingScales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(0, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// MX_QUANT 错误 x dtype → CheckTensorDataTypeMxfp8 失败
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5MxQuantBadXDtype)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{64, 224}, {64, 224}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(4, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_FAILED, 0U);
}

// MX_QUANT_CLIP 成功
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5MxQuantClipSuccess)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{64, 224}, {64, 224}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(5, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// NON_QUANT FP8 + float scales 成功
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5NonQuantFp8FloatScales)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    auto attrs = MakeV3A5Attrs(0, "fullmesh_v2", 0, 0);
    // shared=0 时 moeExpertNum 须整除 epWorldSize
    attrs[MOE_EXPERT_NUM_INDEX] = {"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)};
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// PERTOKEN 动态量化
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5PertokenDynamicQuant)
{
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("MoeDistributeDispatchV3",
                                              {
                                                  {{{2052}, {2052}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{8, 7168}, {8, 7168}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{8, 7}, {8, 7}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 7168}, {64, 7168}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8192}, {8192}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              MakeV3A5Attrs(2, "fullmesh_v2"), &compileInfo, "3510", 20, 196608);
    Mc2ExecuteTestCase(tilingContextPara, {{"rankNum", 8}}, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// 8 卡、H=1024，按固定状态区和 7 个对端的三槽窗口计算。
constexpr int64_t DISPATCH_WINDOW_BYTES = (1024 + 32 + 7 * (3 * 128 * 2 + 20)) * 1024;

struct A5UrmaDispatchCase {
    int64_t quantMode = 0;
    ge::DataType outputType = ge::DT_BF16;
    int64_t bs = 513;
    int64_t globalBs = 0;
    int64_t windowBytes = 1LL << 30;
    int64_t ranksPerServer = 8;
    const char* commAlg = "fullmesh_v2";
    uint64_t ubBytes = 256 * 1024;
    uint64_t aivNum = 64;
    bool expertScales = false;
    int64_t scaleCols = 0;
    int64_t contextSize = Mc2Aclnn::MC2_CONTEXT_ELEMS;
};

static bool RunA5UrmaDispatch(const A5UrmaDispatchCase& test, TilingInfo& result)
{
    using Tensor = gert::TilingContextPara::TensorDescription;
    using Value = Ops::Transformer::AnyValue;
    // Eight ranks with one expert each, so the receive capacity is exactly global_bs.
    const int64_t rows = test.globalBs == 0 ? test.bs * 8 : test.globalBs;
    auto attrs = MakeV3A5Attrs(test.quantMode, test.commAlg, 0, 0);
    attrs[MOE_EXPERT_NUM_INDEX] = {"moe_expert_num", Value::CreateFrom<int64_t>(8)};
    attrs[CCL_BUFFER_SIZE_INDEX] = {"ccl_buffer_size", Value::CreateFrom<int64_t>(test.windowBytes)};
    attrs[GLOBAL_BS_INDEX] = {"global_bs", Value::CreateFrom<int64_t>(test.globalBs)};
    attrs.emplace_back("y_dtype", Value::CreateFrom<int64_t>(test.outputType));
    attrs.emplace_back("rank_size_per_server", Value::CreateFrom<int64_t>(test.ranksPerServer));

    std::vector<Tensor> inputs = {{{{test.contextSize}, {test.contextSize}}, ge::DT_INT32, ge::FORMAT_ND},
                                  {{{test.bs, 1024}, {test.bs, 1024}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{test.bs, 4}, {test.bs, 4}}, ge::DT_INT32, ge::FORMAT_ND}};
    Tensor scales({{rows}, {rows}}, ge::DT_FLOAT, ge::FORMAT_ND);
    if (test.scaleCols > 0) {
        inputs[1] = {{{test.bs, 1024}, {test.bs, 1024}}, test.outputType, ge::FORMAT_ND};
        inputs.push_back({{{test.bs, test.scaleCols}, {test.bs, test.scaleCols}}, ge::DT_FLOAT, ge::FORMAT_ND});
        scales = {{{rows, test.scaleCols}, {rows, test.scaleCols}}, ge::DT_FLOAT, ge::FORMAT_ND};
    } else if (test.quantMode == 1) {
        inputs.push_back({{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND});
    } else if (test.quantMode == 3) {
        scales = {{{rows, 8}, {rows, 8}}, ge::DT_FLOAT, ge::FORMAT_ND};
    } else if (test.quantMode == 4 || test.quantMode == 5) {
        scales = {{{rows, 32}, {rows, 32}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
    }
    std::vector<Tensor> outputs = {{{{rows, 1024}, {rows, 1024}}, test.outputType, ge::FORMAT_ND},
                                   scales,
                                   {{{rows * 128}, {rows * 128}}, ge::DT_INT32, ge::FORMAT_ND},
                                   {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                   {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                   {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND}};
    if (test.expertScales) {
        inputs.push_back({{}, ge::DT_FLOAT, ge::FORMAT_ND});
        inputs.push_back({{}, ge::DT_BOOL, ge::FORMAT_ND});
        inputs.push_back({{{test.bs, 4}, {test.bs, 4}}, ge::DT_FLOAT, ge::FORMAT_ND});
        outputs.push_back({{{rows}, {rows}}, ge::DT_FLOAT, ge::FORMAT_ND});
    }
    struct MoeDistributeDispatchV3CompileInfo {
    } compileInfo;
    gert::TilingContextPara params("MoeDistributeDispatchV3", inputs, outputs, attrs, &compileInfo, "3510", test.aivNum,
                                   test.ubBytes);
    if (test.aivNum == 1) {
        params.socInfoString_ =
            R"({"hardware_info":{"CORE_NUM":1,"cube_core_cnt":1,"vector_core_cnt":1,"UB_SIZE":262144}})";
    }
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", 8}});
    const bool ok = ExecuteTiling(params, result);
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    return ok;
}

#if MC2_MOE_A5_URMA_SUPPORTED
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaSlotLayoutAndWorkspace)
{
    struct LayoutCase {
        A5UrmaDispatchCase input;
        int64_t key;
        uint64_t tokenBytes;
        uint64_t scaleBytes;
    };
    const LayoutCase cases[] = {{{0, ge::DT_BF16}, 1440, 2048, 0},        {{1, ge::DT_INT8}, 1457, 1024, 0},
                                {{2, ge::DT_INT8}, 1442, 1024, 4},        {{3, ge::DT_FLOAT8_E5M2}, 1443, 1024, 32},
                                {{4, ge::DT_FLOAT4_E2M1}, 1444, 512, 32}, {{5, ge::DT_FLOAT8_E4M3FN}, 1445, 1024, 32}};
    for (const auto& test : cases) {
        SCOPED_TRACE(test.input.quantMode);
        TilingInfo result;
        ASSERT_TRUE(RunA5UrmaDispatch(test.input, result));
        EXPECT_EQ(result.tilingKey, test.key);
        ASSERT_GE(result.tilingDataSize, sizeof(MoeDistributeDispatchV2TilingData));
        const auto* data = reinterpret_cast<const MoeDistributeDispatchV2TilingData*>(result.tilingData.get());
        const auto& layout = data->moeDistributeDispatchV2Info.a5Urma;
        EXPECT_EQ(data->moeDistributeDispatchV2Info.globalBs, 513U * 8U);
        EXPECT_EQ(layout.commAivNum, 7U);
        EXPECT_EQ(layout.packAivNum + layout.commAivNum, data->moeDistributeDispatchV2Info.aivNum);
        EXPECT_EQ(layout.ringDepth, 3U);
        EXPECT_EQ(layout.tokenNumPerSlot, 128U);
        EXPECT_EQ(layout.tokenDataBytes, test.tokenBytes);
        EXPECT_EQ(layout.scaleOutBytes, test.scaleBytes);
        EXPECT_EQ(layout.scaleOffset, 128 * test.tokenBytes);
        EXPECT_EQ(layout.tripletOffset, 128 * (test.tokenBytes + test.scaleBytes));
        EXPECT_EQ(layout.topkWeightOffset, layout.tripletOffset + 128 * 3 * sizeof(int32_t));
        EXPECT_EQ(layout.boundSlotBytes, 128U * (2U * 1024U + 16U));
        EXPECT_LE(layout.topkWeightOffset + 128 * sizeof(float), layout.boundSlotBytes);
        EXPECT_LE(layout.dispatchDataOffset + 7 * layout.ringDepth * layout.boundSlotBytes, DISPATCH_WINDOW_BYTES);
        EXPECT_EQ(layout.packBufferNum, 2U);
        ASSERT_EQ(result.workspaceSizes.size(), 1U);
        const int64_t workspaceBytes = layout.countSendOffset + 7 * (layout.countRowBytes + 64);
        EXPECT_EQ(result.workspaceSizes[0], workspaceBytes + 16 * 1024 * 1024);
    }
}

#endif

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaUsesConfiguredCapacityAndExactWindow)
{
    A5UrmaDispatchCase test;
    test.bs = 512;
    test.ranksPerServer = 0;
    TilingInfo mte;
    ASSERT_TRUE(RunA5UrmaDispatch(test, mte));
    EXPECT_EQ(mte.tilingKey, 1056);
    test.globalBs = 513 * 8;
    test.commAlg = "";
    TilingInfo urma;
#if MC2_MOE_A5_URMA_SUPPORTED
    ASSERT_TRUE(RunA5UrmaDispatch(test, urma));
    EXPECT_EQ(urma.tilingKey, 1440);
    ASSERT_GE(urma.tilingDataSize, sizeof(MoeDistributeDispatchV2TilingData));
    const auto* data = reinterpret_cast<const MoeDistributeDispatchV2TilingData*>(urma.tilingData.get());
    EXPECT_EQ(data->moeDistributeDispatchV2Info.globalBs, static_cast<uint32_t>(test.globalBs));
    test.windowBytes = DISPATCH_WINDOW_BYTES;
    TilingInfo exact;
    EXPECT_TRUE(RunA5UrmaDispatch(test, exact));
    --test.windowBytes;
    TilingInfo shortWindow;
    EXPECT_FALSE(RunA5UrmaDispatch(test, shortWindow));
    test.windowBytes = DISPATCH_WINDOW_BYTES;
    --test.contextSize;
    TilingInfo shortContext;
    EXPECT_FALSE(RunA5UrmaDispatch(test, shortContext));
#else
    EXPECT_FALSE(RunA5UrmaDispatch(test, urma));
#endif
}

#if MC2_MOE_A5_URMA_SUPPORTED
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaBoundsForwardedScalesBySlotCapacity)
{
    A5UrmaDispatchCase test;
    test.outputType = ge::DT_FLOAT8_E5M2;
    test.scaleCols = 256; // H = 1024: one FP8 row and 256 FP32 scales fill the 2H payload.
    TilingInfo exact;
    EXPECT_TRUE(RunA5UrmaDispatch(test, exact));
    ++test.scaleCols;
    TilingInfo overflow;
    EXPECT_FALSE(RunA5UrmaDispatch(test, overflow));
}

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaSupportsFullMeshAcrossServers)
{
    for (const char* algorithm : {"fullmesh_v1", "fullmesh_v2", ""}) {
        SCOPED_TRACE(algorithm);
        A5UrmaDispatchCase test;
        test.ranksPerServer = 4;
        test.commAlg = algorithm;
        TilingInfo result;
        ASSERT_TRUE(RunA5UrmaDispatch(test, result));
        EXPECT_EQ(result.tilingKey, 1440);
    }
}

#endif

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5HierarchyKeepsRoceCapacityLimit)
{
    A5UrmaDispatchCase test;
    test.ranksPerServer = 4;
    test.commAlg = "hierarchy";
    test.expertScales = true;
    test.bs = 512;
    TilingInfo small;
    ASSERT_TRUE(RunA5UrmaDispatch(test, small));
    EXPECT_EQ(small.tilingKey, 1344U);

    test.globalBs = 513 * 8;
    TilingInfo large;
    EXPECT_FALSE(RunA5UrmaDispatch(test, large));
    test.globalBs = 0;
    test.bs = 513;
    TilingInfo actualLarge;
    EXPECT_FALSE(RunA5UrmaDispatch(test, actualLarge));
}

#if MC2_MOE_A5_URMA_SUPPORTED
TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaSingleCoreSharesPackingAndCommunication)
{
    A5UrmaDispatchCase test;
    test.aivNum = 1;
    TilingInfo result;
    ASSERT_TRUE(RunA5UrmaDispatch(test, result));
    ASSERT_GE(result.tilingDataSize, sizeof(MoeDistributeDispatchV2TilingData));
    const auto* data = reinterpret_cast<const MoeDistributeDispatchV2TilingData*>(result.tilingData.get());
    const auto& info = data->moeDistributeDispatchV2Info;
    EXPECT_EQ(info.aivNum, 1U);
    EXPECT_EQ(info.a5Urma.commAivNum, 1U);
    EXPECT_EQ(info.a5Urma.packAivNum, 1U);
    EXPECT_EQ(info.a5Urma.pollBytes, 64U * (2U + 72U - 7U));
    EXPECT_GT(info.a5Urma.packBufferNum, 0U);
    EXPECT_GE(info.a5Urma.packScratchBytes, info.a5Urma.countTableRowBytes);
}

TEST_F(MoeDistributeDispatchV3Arch35TilingTest, A5UrmaRejectsInvalidCapacityAndUb)
{
    A5UrmaDispatchCase test;
    TilingInfo result;
    test.commAlg = "invalid";
    EXPECT_FALSE(RunA5UrmaDispatch(test, result));
    test.commAlg = "fullmesh_v2";
    test.globalBs = 1LL << 32;
    EXPECT_FALSE(RunA5UrmaDispatch(test, result));
    test.globalBs = 1LL << 31;
    EXPECT_FALSE(RunA5UrmaDispatch(test, result));
    test.globalBs = 0;
    test.ubBytes = 32 * 1024;
    EXPECT_FALSE(RunA5UrmaDispatch(test, result));
}

#endif

} // namespace MoeDistributeDispatchV3Arch35UT
