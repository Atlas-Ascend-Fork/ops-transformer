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
#include <limits>
#include <memory>
#include <gtest/gtest.h>
#include "../../../op_host/moe_gating_top_k_softmax_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;

namespace {
void InitTilingPlatformInfo(fe::PlatFormInfos& platformInfo)
{
    platformInfo.Init();
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    socInfos["ai_core_cnt"] = "40";
    socInfos["l2_size"] = "33554432";
    socInfos["core_type_list"] = "AICore";
    aicoreSpec["ub_size"] = "196608";
    aicoreSpec["l1_size"] = "524288";
    std::map<std::string, std::string> versions = {{"NpuArch", "2201"}, {"Short_SoC_version", "Ascend910B"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("version", versions);
}
} // namespace

class MoeGatingTopKSoftmaxTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeGatingTopKSoftmaxTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeGatingTopKSoftmaxTiling TearDown" << std::endl;
    }
};

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_001)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 3;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_002)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 5;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_003)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_004)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_005)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 14;
    string expectTilingData = "1099511627790 68719476752 34359738400 274877906952 17179869188 4294967297 17179869188 "
                              "93823560581124 549755857578 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_006)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_007)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24}, {1, 24}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_008)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24}, {1, 24}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_009)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 5000}, {1, 1, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_out_lastdim_not_k)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 1}, {1, 24, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 2}, {1, 24, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 2}, {1, 24, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_010)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 24, 8}, {1, 24, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 4}, {1, 24, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 4}, {1, 24, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 4}, {1, 24, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData =
        "103079215113 34359738376 17179869216 103079215112 4294967297 4294967297 4294967297 365072220161 137438953642 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_011)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "1099511627785 34359738376 17179869216 274877906952 17179869188 4294967297 17179869188 "
                              "365072220164 549755814058 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_012)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 4}, {1, 256, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "1099511627785 34359738376 17179869216 274877906952 17179869188 4294967297 17179869188 "
                              "365072220164 549755814058 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_013)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 13;
    string expectTilingData = "1099511627789 68719476752 34359738400 274877906952 17179869188 4294967297 17179869188 "
                              "93823560581124 549755857578 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_014)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 256}, {1, 256, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 15;
    string expectTilingData = "1099511627791 1099511628032 34359738624 274877906952 17179869188 4294967297 17179869188 "
                              "93823560581124 4398046554794 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_015)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 256}, {1, 256, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 16;
    string expectTilingData = "1099511627792 1099511628032 34359738624 274877906952 17179869188 4294967297 17179869188 "
                              "93823560581124 4398046554794 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_016)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 256, 256}, {1, 256, 256}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 17;
    string expectTilingData = "1099511627793 1099511628032 34359738624 274877906952 17179869188 4294967297 17179869188 "
                              "93823560581124 4398046554794 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// K full-load path: col > MAX_COL_IN_UB (98304), e_k/perf not capable
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_k_full_load_float)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 1, 100000}, {1, 1, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 6;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_k_full_load_float16)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 1, 100000}, {1, 1, 100000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 7;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_k_full_load_bf16)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 1, 100000}, {1, 1, 100000}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_k_full_load_ub_split)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 1, 200000}, {1, 1, 200000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 1, 16}, {1, 1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 6;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_k_full_load_k_too_large)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 1, 100000}, {1, 1, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 5000}, {1, 1, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 5000}, {1, 1, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 1, 5000}, {1, 1, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

// arch35 / regbase path (Ascend950, priority 100)
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_succ_01)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 256}, {1, 16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100000, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_succ_02_with_finished)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 256}, {1, 16, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16}, {1, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100001, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_succ_03_need_pad)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 72}, {1, 16, 72}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100010, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_succ_04_need_pad_with_finished)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 72}, {1, 16, 72}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16}, {1, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100011, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_succ_05_multi_row)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 512, 256}, {1, 512, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 512, 16}, {1, 512, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 512, 16}, {1, 512, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 512, 16}, {1, 512, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100000, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_fail_expert_too_large)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 2049}, {1, 16, 2049}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// 310P path (Ascend310P, priority 200; FP16 only for tilingKey 18)
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_succ_01)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 256}, {1, 16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 8, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 18, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_succ_02_with_finished)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 256}, {1, 16, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 16}, {1, 16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 8, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 18, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_succ_03_multi_row)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 48, 256}, {1, 48, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 48, 16}, {1, 48, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 48, 16}, {1, 48, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 48, 16}, {1, 48, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo, "Ascend310P", 8, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 18, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_fail_expert_misalign)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 16, 17}, {1, 16, 17}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 16, 8}, {1, 16, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 8, 262144);
    // DoOpTiling logs misalign error but returns false(=GRAPH_SUCCESS); skip tilingKey check
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

// [FIX regression] tail-shard UB overflow: oneCoreRow = Align(min(row, ubBound), 16*blockNum)
// rounds 25 up to 160 for blockNum=10. When row < 160, activateCore collapses to 1 and the
// whole input becomes one tail shard; non-8-multiple shards in (144, 159] overflow the
// softmax UB budget and corrupt the output (TopK garbage indices, empty generations in
// vLLM GSM8K). The guard shrinks oneCoreRow by 16 until both shards fit UB.
// Fake platform: "Ascend310P", coreNum=10, ubSize=262144 -> blockNum=10, ubRowBound=25.
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_tail_overflow_156_rows)
{
    // row=156 (GSM8K batch shape from the field incident): old tiling gave oneCoreRow=160,
    // activateCore=1, tailRow=156 -> softmax single-block ~400KB > 245760B UB. Guard must
    // shrink to oneCoreRow=144, activateCore=2, tailRow=12 (both shards fit UB).
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {10, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 156, 256}, {1, 156, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 156, 8}, {1, 156, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 156, 8}, {1, 156, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 156, 8}, {1, 156, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 10, 262144);
    // tilingKey 18 = 310P fp16 path. Decode the packed int32 fields directly from the raw
    // tiling data (row/col/k/kAlign/blockNum/workspaceSize/hasFinished precede them) and
    // assert the guard produced the expected shard split:
    // row=156 must split as oneCoreRow=144 / activateCore=2 / tailRow=12.
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    const int32_t* packed = reinterpret_cast<const int32_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(packed[8], 144); // oneCoreRow
    EXPECT_EQ(packed[9], 2);   // activateCore
    EXPECT_EQ(packed[10], 12); // tailRow
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_tail_overflow_152_rows_unchanged)
{
    // row=152 stays on the healthy path: oneCoreRow=160, activateCore=1, tailRow=152
    // (152 = 8-multiple -> 4 even softmax blocks). Guard must NOT touch it.
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {10, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 152, 256}, {1, 152, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 152, 8}, {1, 152, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 152, 8}, {1, 152, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 152, 8}, {1, 152, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 10, 262144);
    // row=152 must stay unguarded: oneCoreRow=160 / activateCore=1 / tailRow=152 (8-multiple,
    // 4 even softmax blocks). The guard must not touch healthy shapes.
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    const int32_t* packed = reinterpret_cast<const int32_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(packed[8], 160);  // oneCoreRow
    EXPECT_EQ(packed[9], 1);    // activateCore
    EXPECT_EQ(packed[10], 152); // tailRow
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_310p_tail_overflow_huge_col_rejected)
{
    // With a very wide expert dimension (col=2064) even the 16-row minimum shard needs
    // (16/4+16)*2064*6 = 247680B > 245760B UB, so no feasible shard exists. The tiling
    // must fail explicitly (GRAPH_FAILED) instead of silently emitting an overflowing
    // shard. col=2064 is 32-byte aligned for fp16 (2064*2 % 32 == 0).
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {10, 262144};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{1, 40, 2064}, {1, 40, 2064}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 40, 8}, {1, 40, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 40, 8}, {1, 40, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 40, 8}, {1, 40, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend310P", 10, 262144);
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// #9025: input shape/desc pointers must be checked before dereference in
// GetShapeAttrsInfo. An uninstantiated x input makes GetInputDesc(0) and
// GetInputShape(0) return nullptr; the tiling must fail explicitly (no host
// crash).
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_missing_x_input)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// #8374 (v1同型守卫): CheckOutContiguous must not silently pass when the
// output carries a non-contiguous view descriptor whose stride dimnum does
// not match the storage shape dimnum. Contiguity cannot be verified in that
// case, so the tiling must reject the output instead of writing with a
// contiguous layout into a view whose addressing is unknown.
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_out_stride_dimnum_mismatch)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    fe::PlatFormInfos platformInfo;
    InitTilingPlatformInfo(platformInfo);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto xTensor =
        std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                       gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    inputs.push_back(xTensor.get());
    tensorKeepAlive.push_back(std::move(xTensor));

    // y carries a view descriptor (TensorV2) whose stride has 2 dims while
    // the storage shape has 3 dims.
    auto yOut =
        std::make_unique<gert::TensorV2>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                         gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                         gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    yOut->MutableStride() = gert::Stride({16, 1});
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(yOut.get())};
    std::unique_ptr<gert::TensorV2> yOutKeepAlive = std::move(yOut);

    auto addPlainOutput = [&](ge::DataType dtype) {
        auto tensor =
            std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                           gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                           gert::TensorPlacement::kOnHost, dtype, nullptr);
        outputs.push_back(tensor.get());
        tensorKeepAlive.push_back(std::move(tensor));
    };
    addPlainOutput(ge::DT_INT32);
    addPlainOutput(ge::DT_INT32);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKSoftmax")
                             .IrInstanceNum({1}, {1, 1, 1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("k", static_cast<int64_t>(16))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

// 出参携带view描述且stride维度数与storage shape一致时, CheckOutContiguous需逐维校验
// stride是否等于连续布局: 连续stride应全部通过校验并放行tiling。
TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_out_stride_contiguous_accepted)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    fe::PlatFormInfos platformInfo;
    InitTilingPlatformInfo(platformInfo);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto xTensor =
        std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                       gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    inputs.push_back(xTensor.get());
    tensorKeepAlive.push_back(std::move(xTensor));

    // 三个出参均携带view描述, stride与连续布局一致({256*16, 16, 1})。
    std::vector<std::unique_ptr<gert::TensorV2>> outputKeepAlive;
    std::vector<gert::Tensor*> outputs;
    auto addContiguousOutput = [&](ge::DataType dtype) {
        auto tensor =
            std::make_unique<gert::TensorV2>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                             gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                             gert::TensorPlacement::kOnHost, dtype, nullptr);
        tensor->MutableStride() = gert::Stride({4096, 16, 1});
        outputs.push_back(reinterpret_cast<gert::Tensor*>(tensor.get()));
        outputKeepAlive.push_back(std::move(tensor));
    };
    addContiguousOutput(ge::DT_FLOAT16);
    addContiguousOutput(ge::DT_INT32);
    addContiguousOutput(ge::DT_INT32);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKSoftmax")
                             .IrInstanceNum({1}, {1, 1, 1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("k", static_cast<int64_t>(16))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_SUCCESS);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_rows_over_int32_rejected)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmax",
        {
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_k_times_rows_over_int32_rejected)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{2097152, 1024}, {2097152, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2097152, 1024}, {2097152, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2097152, 1024}, {2097152, 1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2097152, 1024}, {2097152, 1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1024)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_regbase_k_times_rows_equal_int32_accepted)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{2147483647, 32}, {2147483647, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2147483647, 1}, {2147483647, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2147483647, 1}, {2147483647, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2147483647, 1}, {2147483647, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend950");
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100000, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_910b_k_times_rows_over_int32_accepted)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{2097153, 1024}, {2097153, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2097153, 1024}, {2097153, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2097153, 1024}, {2097153, 1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2097153, 1024}, {2097153, 1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1024)},
                                              },
                                              &compileInfo, "Ascend910B");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_910b_rows_over_int32_accepted)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmax",
        {
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        },
        &compileInfo, "Ascend910B");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_parse_stub)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_SUCCESS);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_2d_shape)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_out_stride_dim_mismatch)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    fe::PlatFormInfos platformInfo;
    InitTilingPlatformInfo(platformInfo);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto xTensor =
        std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                       gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    inputs.push_back(xTensor.get());
    tensorKeepAlive.push_back(std::move(xTensor));

    // y stride has the right dimnum but dim 1 stride (32) differs from the
    // contiguous expectation (16), so the output must be rejected.
    auto yOut =
        std::make_unique<gert::TensorV2>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                         gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                         gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
    yOut->MutableStride() = gert::Stride({4096, 32, 1});
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(yOut.get())};
    std::unique_ptr<gert::TensorV2> yOutKeepAlive = std::move(yOut);

    auto addPlainOutput = [&](ge::DataType dtype) {
        auto tensor =
            std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                           gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                           gert::TensorPlacement::kOnHost, dtype, nullptr);
        outputs.push_back(tensor.get());
        tensorKeepAlive.push_back(std::move(tensor));
    };
    addPlainOutput(ge::DT_INT32);
    addPlainOutput(ge::DT_INT32);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKSoftmax")
                             .IrInstanceNum({1}, {1, 1, 1})
                             .InputTensors(inputs)
                             .OutputTensors(outputs)
                             .Attr("k", static_cast<int64_t>(16))
                             .CompileInfo(&compileInfo)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(workspace)
                             .Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_small_ub)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 384};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 16}, {4, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 16}, {4, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo, "Ascend910B", 40, 384);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_perf_bf16_col_small)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 4}, {4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_perf_float_col_mid)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_zero_dim)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{0, 16}, {0, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0, 4}, {0, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{0, 4}, {0, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 4}, {0, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_fail_zero_last_dim)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 0}, {4, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 0}, {4, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 0}, {4, 0}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 0}, {4, 0}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxTiling, moe_gating_top_k_softmax_tiling_perf_small_ub)
{
    optiling::MoeGatingTopKSoftmaxCompileInfo compileInfo = {40, 512};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmax",
                                              {
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, "Ascend910B", 40, 512);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}
