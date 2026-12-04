/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <string>
#include <set>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"

using namespace std;

class MhcSinkhornTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MhcSinkhornTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MhcSinkhornTiling TearDown" << std::endl;
    }
};

// 与 op_host/mhc_sinkhorn_tiling.h 的 MhcSinkhornCompileInfo 保持同构：
// TilingParse 写入 coreNum/ubSize，Tiling 阶段经 GetCompileInfo 读取。
// mock 取 950PR 规格：64 AIV、UB 256KB（262144B）。
struct MhcSinkhornCompileInfo {
    int64_t coreNum;
    int64_t ubSize;
};

// TilingData 原始内存按 int64 解释：首个 8B 为 float eps（位模式含填充，不稳定），
// 从 offset 8B 起比对 10 个 int64 字段（tilingDataReservedLen=1）：
// num_iters out_flag n usedCoreNum tNormCoreLoop tUbFactor tUbFactorTail tTailCoreLoop tUbTailTail tNormCore
// 期望值由 mhc_sinkhorn_base_tiling.cpp 分核公式逐式计算（golden.split_cores 模型 16/16 交叉验证一致）。

// ==================== 正常用例 ====================

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_4d_fp32_950_success)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{163840}, {163840}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{40960}, {40960}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 1;
    string expectTilingDataStr = "20 1 4 64 1 2 2 1 2 2 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 1);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_3d_fp32_950_success)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1024, 6, 6}, {1024, 6, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1024, 6, 6}, {1024, 6, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1474560}, {1474560}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{245760}, {245760}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(15)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 1;
    string expectTilingDataStr = "15 1 6 64 1 16 16 1 16 16 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 1);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_4d_fp32_out_flag0_950_success)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 0;
    string expectTilingDataStr = "20 0 4 64 1 2 2 1 2 2 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 1);
}

// UB 受限分支（BackwardSplitCore 缩水）：T=16384 时 norm/sum 队列预算超出
// (262144-64-768)/2=130656B，backward 单 piece 1024B、forward 单 piece 848B，
// tUbFactor = min(152, 120) = 120（对齐 8）。旧 2 倍占用公式下此处为 80。
TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_ub_limited_tUbFactor_950_success)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{16384, 8, 8}, {16384, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16384, 8, 8}, {16384, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4194304}, {4194304}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{524288}, {524288}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend950");
    uint64_t expectTilingKey = 1;
    string expectTilingDataStr = "2 1 8 64 3 120 16 3 16 256 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 1);
}

// ==================== 异常用例 ====================

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_invalid_n_950_failed)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 5, 5}, {1, 128, 5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 5, 5}, {1, 128, 5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_invalid_num_iters_950_failed)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(101)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_invalid_out_flag_950_failed)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_invalid_dtype_950_failed)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcSinkhornTiling, test_mhc_sinkhorn_out_flag1_norm_size_mismatch_950_failed)
{
    MhcSinkhornCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MhcSinkhorn",
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 128, 4, 4}, {1, 128, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16384}, {16384}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{40960}, {40960}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
                                                  {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(20)},
                                                  {"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
