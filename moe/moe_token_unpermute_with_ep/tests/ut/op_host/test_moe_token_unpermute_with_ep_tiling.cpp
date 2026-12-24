/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_moe_token_unpermute_with_ep_tiling.cpp
 * \brief
 */
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "../../../op_host/moe_token_unpermute_with_ep_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include <nlohmann/json.hpp>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;

namespace {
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

struct MoeTokenUnpermuteWithEpCompileInfo {};

class MoeTokenUnpermuteWithEpTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeTokenUnpermuteWithEpTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeTokenUnpermuteWithEpTiling TearDown" << std::endl;
    }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    if (tiling_data == nullptr) {
        return "";
    }
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_none_bf16)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49152, 5120}, {49152, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{6144, 8}, {6144, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{6144, 5120}, {6144, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 6144})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 3;
    string expectTilingData = "5120 0 8 1 6144 49152 5120 1 0 96 0 96 1 0 4 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_none_bf16_2)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{6143, 20480}, {6143, 20480}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{6144}, {6144}}, ge::DT_INT32, ge::FORMAT_ND},
            //{{{0}, {0}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{768, 20480}, {768, 20480}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 6144})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "20480 1 8 1 6144 6143 17920 1 2560 12 0 12 1 0 2 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_not_none_bf16)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49150, 5120}, {49150, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{6144, 8}, {6144, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{6144, 5120}, {6144, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 49151})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 3;
    string expectTilingData = "5120 0 8 1 49151 49150 5120 1 0 96 0 96 1 0 4 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_none_fp16)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{6143, 20480}, {6143, 20480}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{6144}, {6144}}, ge::DT_INT32, ge::FORMAT_ND},
            //{{{6144, 8}, {6144, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{768, 20480}, {768, 20480}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 6144})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "20480 1 8 1 6144 6143 17920 1 2560 12 0 12 1 0 2 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_not_none_fp16)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49150, 5120}, {49150, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{6144, 8}, {6144, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{6144, 5120}, {6144, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 49151})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 2;
    string expectTilingData = "5120 0 8 1 49151 49150 5120 1 0 96 0 96 1 0 4 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_none_fp32)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{6143, 20480}, {6143, 20480}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6144}, {6144}}, ge::DT_INT32, ge::FORMAT_ND},
            //{{{6144, 8}, {6144, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{768, 20480}, {768, 20480}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 49151})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "20480 1 8 1 49151 6143 20480 1 0 12 0 12 1 0 2 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_not_none_fp32)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49150, 5120}, {49150, 5120}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{6144, 8}, {6144, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{6144, 5120}, {6144, 5120}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 49151})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "5120 0 8 1 49151 49150 5120 1 0 96 0 96 1 0 4 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_small_tokens_num_core)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_without_range_attr)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_small_ub_token_split)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49152, 8192}, {49152, 8192}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{768, 64}, {768, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{768, 8192}, {768, 8192}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 768})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo, "Ascend910B", 64, 16384);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 3);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_probs_invalid_dtype)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_input_topk_invalid)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_tokens_unknown_dtype)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, static_cast<ge::DataType>(100), ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, static_cast<ge::DataType>(100), ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_indices_int64_dtype)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_tokens_not_2d)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_num_topk_less_than_1)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{49152, 5120}, {49152, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{49152}, {49152}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{6144, 8}, {6144, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{6144, 5120}, {6144, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 6144})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_probs_topk_mismatch)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 4}, {8, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_probs_dim_mismatch)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{64, 128}, {64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 8})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_probs_topk_too_large)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{513, 128}, {513, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{513}, {513}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 513}, {1, 513}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 128}, {1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(513)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_parse)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo = {};
    fe::PlatFormInfos platformInfo;
    InitParsePlatformInfo(platformInfo);
    const char* compileJson =
        R"({"hardware_info": {"UB_SIZE": 262144, "CORE_NUM": 64, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "BT_SIZE": 0, "load3d_constraints": "1", "socVersion":"Ascend910B"}})";

    gert::OpTilingParseContextBuilder builder;
    auto holder = builder.OpType(ge::AscendString("MoeTokenUnpermuteWithEp"))
                      .OpName(ge::AscendString("MoeTokenUnpermuteWithEp"))
                      .IOInstanceNum({1, 1, 1}, {1})
                      .InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompiledJson(compileJson)
                      .CompiledInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .Build();
    auto* parseContext = holder.GetContext();
    ASSERT_NE(parseContext, nullptr);

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeTokenUnpermuteWithEp");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// 本算子 aclnn 适配层自动生成, 不会对出参做 Contiguous/ViewCopy。出参携带非连续 view 描述时,
// tiling 必须拒绝执行(561002), 否则会按连续布局写入造成数据错位。
// out 的 StorageShape 为 {3,2}, view stride 为 {4,2}(末维 stride=2), 属末维非连续。
TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_fail_out_non_contiguous_stride)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    InitParsePlatformInfo(platformInfo);

    auto inputTokens = std::make_unique<gert::Tensor>(
        gert::StorageShape({3, 2}, {3, 2}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    auto inputIndices = std::make_unique<gert::Tensor>(
        gert::StorageShape({3}, {3}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    std::vector<gert::Tensor*> inputs = {inputTokens.get(), inputIndices.get()};

    auto outTensor = std::make_unique<gert::TensorV2>(
        gert::StorageShape({3, 2}, {3, 2}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    outTensor->MutableStride() = gert::Stride({4, 2});
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(outTensor.get())};

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeTokenUnpermuteWithEp")
                             .IrInstanceNum({1, 1}, {1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("num_topk", static_cast<int64_t>(1))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeTokenUnpermuteWithEp");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

// out 携带 view 描述但 stride 维度数与 storage shape 不一致时, 连续性无法判定, tiling 必须拒绝。
TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_fail_out_stride_dimnum_mismatch)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    InitParsePlatformInfo(platformInfo);

    auto inputTokens = std::make_unique<gert::Tensor>(
        gert::StorageShape({3, 2}, {3, 2}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    auto inputIndices = std::make_unique<gert::Tensor>(
        gert::StorageShape({3}, {3}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    std::vector<gert::Tensor*> inputs = {inputTokens.get(), inputIndices.get()};

    // stride 只有 1 维, storage shape 是 2 维。
    auto outTensor = std::make_unique<gert::TensorV2>(
        gert::StorageShape({3, 2}, {3, 2}), gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
        gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    outTensor->MutableStride() = gert::Stride({2});
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(outTensor.get())};

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeTokenUnpermuteWithEp")
                             .IrInstanceNum({1, 1}, {1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("num_topk", static_cast<int64_t>(1))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeTokenUnpermuteWithEp");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_prob_none_huge_topk_chunked)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{4096, 64}, {4096, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{91346}, {91346}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 64}, {1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(91346)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "64 1 91346 0 1 4096 64 1 0 1 0 1 1 0 4 62848 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_single_row_960dt)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{4096, 64}, {4096, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{91346}, {91346}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 64}, {1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(91346)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo, "Ascend960DT");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 4);
}

TEST_F(MoeTokenUnpermuteWithEpTiling, test_tiling_single_row_960pr)
{
    MoeTokenUnpermuteWithEpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEp",
        {
            {{{4096, 64}, {4096, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{91346}, {91346}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 64}, {1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"num_topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(91346)},
         {"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1})},
         {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})}},
        &compileInfo, "Ascend960PR");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 4);
}
