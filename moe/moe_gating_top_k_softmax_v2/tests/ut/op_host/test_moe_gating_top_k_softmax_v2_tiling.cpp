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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/moe_gating_top_k_softmax_v2_tiling.h"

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

namespace {
void TouchAllMoeGatingTopKSoftmaxV2TilingDataFields()
{
    optiling::MoeGatingTopKSoftmaxV2TilingData baseData;
    baseData.set_row(4);
    baseData.set_col(16);
    EXPECT_EQ(baseData.get_row(), 4U);
    EXPECT_EQ(baseData.get_col(), 16U);

    optiling::MoeGatingTopKSoftmaxV2PerfRegbaseTilingData regbaseData;
    regbaseData.set_row(4);
    regbaseData.set_col(16);
    regbaseData.set_colBytesAlign(8);
    regbaseData.set_colAlign(16);
    regbaseData.set_k(8);
    regbaseData.set_kAlign(8);
    regbaseData.set_blockNum(1);
    regbaseData.set_blockFormer(4);
    regbaseData.set_blockTail(4);
    regbaseData.set_ubLoopOfFormerBlock(1);
    regbaseData.set_ubLoopOfTailBlock(1);
    regbaseData.set_ubFormer(4);
    regbaseData.set_ubTailOfFormerBlock(4);
    regbaseData.set_ubTailOfTailBlock(4);
    regbaseData.set_topKValuesMask(0);
    regbaseData.set_topKIndicesMask(0);
    regbaseData.set_bufferElemSize(64);
    regbaseData.set_softmaxFlag(1);
    EXPECT_EQ(regbaseData.get_k(), 8U);

    optiling::MoeGatingTopKSoftmaxV2PerfTilingData perfData;
    perfData.set_row(256);
    perfData.set_col(16);
    perfData.set_colBytesAlign(8);
    perfData.set_colAlign(16);
    perfData.set_k(8);
    perfData.set_kAlign(8);
    perfData.set_blockNum(16);
    perfData.set_blockFormer(16);
    perfData.set_blockTail(16);
    perfData.set_ubLoopOfFormerBlock(1);
    perfData.set_ubLoopOfTailBlock(1);
    perfData.set_ubFormer(16);
    perfData.set_ubTailOfFormerBlock(16);
    perfData.set_ubTailOfTailBlock(16);
    perfData.set_topKValuesMask(0);
    perfData.set_topKIndicesMask(0);
    perfData.set_bufferElemSize(256);
    perfData.set_softmaxFlag(1);
    EXPECT_EQ(perfData.get_col(), 16U);
}
} // namespace

class MoeGatingTopKSoftmaxV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeGatingTopKSoftmaxV2Tiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeGatingTopKSoftmaxV2Tiling TearDown" << std::endl;
    }
};

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_001)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 101031;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_002)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                                  {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 101111;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_003)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 102011;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 47);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_004)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 103012;
    string expectTilingData =
        "68719476992 137438953488 34359738376 30064771109 4294967300 30064771073 17179869191 187647121184085 224 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_005)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 103032;
    string expectTilingData =
        "68719476992 137438953488 34359738376 30064771109 4294967300 30064771073 17179869191 187647121184085 224 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_006)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0000;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_007)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24}, {1, 24}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0000;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_008)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24}, {1, 24}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0000;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_009)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 5000}, {1, 24, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 5000}, {1, 1, 5000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(5000)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0000;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces, 70);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_010)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                                  {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 102111;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 47);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_011)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 24, 16}, {1, 24, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 24, 16}, {1, 24, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 24, 7500}, {1, 24, 7500}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 102011;
    string expectTilingData = "0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces, 47);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_012)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    std::string socVersion = "Ascend910B";
    uint64_t coreNum = 40;
    uint64_t ubSize = 196608;
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 256, 8}, {1, 256, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 256, 8}, {1, 256, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, socVersion, coreNum, ubSize);
    uint64_t expectTilingKey = 103012;
    string expectTilingData = "68719476992 137438953488 34359738376 30064771109 4294967300 30064771073 17179869191 "
                              "187647121184085 4294967520 ";
    std::vector<size_t> expectWorkspaces = {16 * 1024 * 1024};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_data_all_fields)
{
    TouchAllMoeGatingTopKSoftmaxV2TilingDataFields();
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_parse_stub)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmaxV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_SUCCESS);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_ascend950_fp16)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 4, 16}, {1, 4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 4, 8}, {1, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 4, 8}, {1, 4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 4, 16}, {1, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    uint64_t expectTilingKey = 103020;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
    // A6 must use the same workspace layout as A5.
    tilingContextPara.socVersion_ = "Ascend960DT";
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_ascend950_fp16_renorm)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 4, 16}, {1, 4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 4, 8}, {1, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 4, 8}, {1, 4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 4, 16}, {1, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    uint64_t expectTilingKey = 103120;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_ascend950_bf16)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    uint64_t expectTilingKey = 103030;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_ascend950_col_small)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 2}, {2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    uint64_t expectTilingKey = 103010;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

// #9025 (v2同型缺陷): input shape/desc pointers must be checked before
// dereference in GetShapeAttrsInfo. An uninstantiated x input makes
// GetInputDesc(0)/GetInputShape(0) return nullptr; the tiling must fail
// explicitly (no host crash).
TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_fail_missing_x_input)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara("MoeGatingTopKSoftmaxV2",
                                              {
                                                  {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 256, 16}, {1, 256, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// #8374: CheckOutContiguous must not silently pass when the output carries a
// non-contiguous view descriptor whose stride dimnum does not match the
// storage shape dimnum. Contiguity cannot be verified in that case, so the
// tiling must reject the output (561002) instead of writing with a contiguous
// layout into a view whose addressing is unknown.
TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_fail_out_stride_dimnum_mismatch)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    fe::PlatFormInfos platformInfo;
    InitTilingPlatformInfo(platformInfo);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto xTensor =
        std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                       gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_BF16, nullptr);
    inputs.push_back(xTensor.get());
    tensorKeepAlive.push_back(std::move(xTensor));

    // yOut carries a view descriptor (TensorV2) whose stride has 2 dims while
    // the storage shape has 3 dims.
    auto yOut =
        std::make_unique<gert::TensorV2>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                         gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                         gert::TensorPlacement::kOnHost, ge::DT_BF16, nullptr);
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
    addPlainOutput(ge::DT_FLOAT);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKSoftmaxV2")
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
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmaxV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_attr_k_over_int32_rejected)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4294967297LL)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_attr_renorm_over_int32_rejected)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 2}, {4, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4294967297LL)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_rows_over_int32_rejected)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{65536, 65536, 1}, {65536, 65536, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_fail_zero_dim)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{0, 16}, {0, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{0, 4}, {0, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{0, 4}, {0, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0, 16}, {0, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_fail_zero_last_dim)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 0}, {4, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 0}, {4, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 0}, {4, 0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 0}, {4, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_910b_rows_over_int32_accepted)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{65537, 65536, 1}, {65537, 65536, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_910b_renorm_invalid_rejected)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 2}, {4, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_tiling_fail_out_stride_dim_mismatch)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    fe::PlatFormInfos platformInfo;
    InitTilingPlatformInfo(platformInfo);

    std::vector<std::unique_ptr<gert::Tensor>> tensorKeepAlive;
    std::vector<gert::Tensor*> inputs;
    auto xTensor =
        std::make_unique<gert::Tensor>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                       gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                       gert::TensorPlacement::kOnHost, ge::DT_BF16, nullptr);
    inputs.push_back(xTensor.get());
    tensorKeepAlive.push_back(std::move(xTensor));

    // yOut stride has the right dimnum but dim 1 stride (32) differs from the
    // contiguous expectation (16), so the output must be rejected.
    auto yOut =
        std::make_unique<gert::TensorV2>(gert::StorageShape({1, 256, 16}, {1, 256, 16}),
                                         gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                                         gert::TensorPlacement::kOnHost, ge::DT_BF16, nullptr);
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
    addPlainOutput(ge::DT_FLOAT);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto contextHolder = gert::TilingContextFaker()
                             .SetOpType("MoeGatingTopKSoftmaxV2")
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
    auto opImpl = spaceRegistry->GetOpImpl("MoeGatingTopKSoftmaxV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_k_full_load_regbase_large_col)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 9000}, {1, 9000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 16}, {1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16}, {1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 9000}, {1, 9000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_k_full_load_small_ub_fail)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 384};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 17}, {4, 17}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 17}, {4, 17}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 40ULL, 384ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_k_renorm_large_col)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{1, 9000}, {1, 9000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 16}, {1, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 16}, {1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 9000}, {1, 9000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 40ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_k_renorm_small_ub_fail)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 384};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 17}, {4, 17}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 17}, {4, 17}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 40ULL, 384ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_perf_renorm1)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 196608};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 40ULL, 196608ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_perf_small_ub)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {40, 512};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend910B", 40ULL, 512ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}

TEST_F(MoeGatingTopKSoftmaxV2Tiling, moe_gating_top_k_softmax_v2_regbase_perf_small_ub)
{
    optiling::MoeGatingTopKSoftmaxV2CompileInfo compileInfo = {48, 512};
    gert::TilingContextPara tilingContextPara(
        "MoeGatingTopKSoftmaxV2",
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
            {"renorm", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"output_softmax_result_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", 48ULL, 512ULL);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max(), "", {});
}
