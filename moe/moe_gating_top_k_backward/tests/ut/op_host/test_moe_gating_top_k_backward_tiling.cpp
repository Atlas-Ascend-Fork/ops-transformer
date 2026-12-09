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
 * \file test_moe_gating_top_k_backward_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/moe_gating_top_k_backward_tiling.h"

using namespace std;

class MoeGatingTopKBackwardTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeGatingTopKBackwardTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeGatingTopKBackwardTiling TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

// ============================================
// Success cases
// ============================================

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_succ_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "64 32 32 47 1 32 1 32 2048 256 8 4 0 1 2178868143328329728 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_succ_02)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{4096, 384}, {4096, 384}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 8}, {4096, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4096, 8}, {4096, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{4096, 384}, {4096, 384}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(0.1f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "64 64 64 35 2 29 2 29 4096 384 8 2 0 1 2178868143299808461 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_succ_03)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{4096, 192}, {4096, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 10}, {4096, 10}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4096, 10}, {4096, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{4096, 192}, {4096, 192}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(2.5f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-10f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "64 64 64 63 2 1 2 1 4096 192 10 2 0 1 3376546329611206656 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_succ_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_succ_softmax_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 10000, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_succ_softmax_renorm1_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 10000, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_fail_renorm_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 1, "", {});
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a3_fail_softmax_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend910B");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 1, "", {});
}

// ============================================
// Fail cases
// ============================================

// Boundary cases 1: empty tensor
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_empty_tensor_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{0, 256}, {0, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{0, 8}, {0, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{0, 8}, {0, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{0, 256}, {0, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_empty_tensor_02)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 0}, {2048, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_empty_tensor_03)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{0, 0}, {0, 0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_empty_tensor_04)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 256}, {2048, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 8}, {2048, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{0, 256}, {0, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary cases 2: tensor dimension mismatch
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_dim_x_norm_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_dim_grad_y_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_dim_expert_idx_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_x_dim_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary cases 3 : tensor shape mismatch
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_y_x_norm_m_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_expert_idx_grad_y_m_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_expert_idx_grad_y_k_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_x_grad_y_m_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 256}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_x_grad_y_n_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary cases 4: k not in valid range
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_k_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 0}, {16, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 0}, {16, 0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_k_02)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary case 5: expertNum not in valid range
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_n_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 2049}, {16, 2049}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 2049}, {16, 2049}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary case 6: normType != 1
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_norm_type_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary cases 7: data type mismatch
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_x_norm_dtype_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_y_dtype_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_expert_idx_dtype_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_grad_x_dtype_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Boundary case 8: UB space insufficient (maxRows <= 0)
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_ub_space_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 2048}, {16, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend910B", 32, 8192, 4096);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ============================================
// A5 (Arch35) K-range validation cases
// ============================================

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_grad_y_k_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 0}, {16, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 0}, {16, 0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_expert_idx_k_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16}, {16, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

// Boundary case A5: grad_x dtype mismatch with grad_y
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_grad_x_dtype_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

// Boundary case A5: UB space insufficient (baseRows <= 0)
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_ub_space_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 2048}, {16, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 2048}, {16, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950", 32, 8192, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

// Boundary case A5: grad_x shape mismatch with x_norm
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_grad_x_shape_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{16, 256}, {16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8}, {16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 8}, {16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

// Boundary case A5: raw tiling data capacity insufficient, memcpy_s failed
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_a5_fail_memcpy_01)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKBackward",
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2048, 10}, {2048, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2048, 192}, {2048, 192}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"norm_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"routed_scaling_factor", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
            {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-20f)},
        },
        &compileInfo, "Ascend950", 64, 262144, 8);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 10000, "", {});
}

// ============================================
// 非连续出参守卫反例: 本算子的aclnn适配层为自动生成, 不会对出参做
// Contiguous/ViewCopy, 非连续 grad_x 视图会被按连续布局写入(实测数据错位,
// 仅约47%元素正确)。tiling 必须直接拒绝(经 GRAPH_PARAM_INVALID 传导为
// 整体 tiling 失败), 而不是静默写错。
// ============================================
static void InitNonContigGuardPlatformInfo(fe::PlatFormInfos& platformInfo, const char* npuArch, const char* socVersion)
{
    platformInfo.Init();
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> vectorSpec;
    socInfos["ai_core_cnt"] = "40";
    socInfos["ai_vector_core_cnt"] = "40";
    socInfos["l2_size"] = "33554432";
    socInfos["core_type_list"] = "AICore,VectorCore";
    aicoreSpec["ub_size"] = "196608";
    aicoreSpec["l1_size"] = "524288";
    vectorSpec["ub_size"] = "196608";
    vectorSpec["l1_size"] = "524288";
    std::map<std::string, std::string> versions = {{"NpuArch", npuArch}, {"Short_SoC_version", socVersion}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetPlatformRes("VectorCoreSpec", vectorSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetCoreNumByCoreType("VectorCore");
    platformInfo.SetPlatformRes("version", versions);
}

static void RunOutNonContiguousGuardCase(const char* npuArch, const char* socVersion, const int64_t m, const int64_t n,
                                         const int64_t k, ge::DataType gradDtype,
                                         const std::initializer_list<int64_t>& outStrides, ge::graphStatus expected)
{
    optiling::MoeGatingTopKBackwardCompileInfo compileInfo = {};
    fe::PlatFormInfos platformInfo;
    InitNonContigGuardPlatformInfo(platformInfo, npuArch, socVersion);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto addInput = [&](ge::DataType dtype, const int64_t rows, const int64_t cols) {
        auto tensor =
            std::make_unique<gert::Tensor>(gert::StorageShape({rows, cols}, {rows, cols}),
                                           gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                           gert::TensorPlacement::kOnHost, dtype, nullptr);
        inputs.push_back(tensor.get());
        tensorKeepAlive.push_back(std::move(tensor));
    };
    addInput(ge::DT_FLOAT, m, n);
    addInput(gradDtype, m, k);
    addInput(ge::DT_INT32, m, k);

    // grad_x 携带视图 stride 描述: 由用例指定(非连续/连续/维度数不一致), 覆盖守卫各判定分支。
    auto gradXOut = std::make_unique<gert::TensorV2>(
        gert::StorageShape({m, n}, {m, n}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, gradDtype, nullptr);
    gradXOut->MutableStride() = gert::Stride(outStrides);
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(gradXOut.get())};

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKBackward")
                             .IrInstanceNum({1, 1, 1}, {1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("renorm", static_cast<int64_t>(0))
                             .Attr("norm_type", static_cast<int64_t>(1))
                             .Attr("routed_scaling_factor", static_cast<float>(1.0f))
                             .Attr("eps", static_cast<float>(1e-20f))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKBackward");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), expected);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_out_non_contiguous_01)
{
    RunOutNonContiguousGuardCase("2201", "Ascend910B", 2048, 256, 8, ge::DT_FLOAT, {512, 1}, ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_fail_out_non_contiguous_01)
{
    RunOutNonContiguousGuardCase("3510", "Ascend950", 2048, 192, 10, ge::DT_BF16, {384, 1}, ge::GRAPH_FAILED);
}

// stride 维度数与 shape 维度数不一致: 连续性无法判定, 拒绝执行。
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_fail_out_stride_dimnum_mismatch_01)
{
    RunOutNonContiguousGuardCase("2201", "Ascend910B", 2048, 256, 8, ge::DT_FLOAT, {512, 256, 1}, ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_fail_out_stride_dimnum_mismatch_01)
{
    RunOutNonContiguousGuardCase("3510", "Ascend950", 2048, 192, 10, ge::DT_BF16, {384, 192, 1}, ge::GRAPH_FAILED);
}

// 携带视图描述但 stride 与行主序连续布局一致(如大张量的整块切片): 守卫放行, tiling 正常成功。
TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_succ_out_contiguous_view_01)
{
    RunOutNonContiguousGuardCase("2201", "Ascend910B", 2048, 256, 8, ge::DT_FLOAT, {256, 1}, ge::GRAPH_SUCCESS);
}

TEST_F(MoeGatingTopKBackwardTiling, moe_gating_top_k_backward_tiling_regbase_succ_out_contiguous_view_01)
{
    RunOutNonContiguousGuardCase("3510", "Ascend950", 2048, 192, 10, ge::DT_BF16, {192, 1}, ge::GRAPH_SUCCESS);
}
