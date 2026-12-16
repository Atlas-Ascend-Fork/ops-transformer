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
#include <gtest/gtest.h>
#include <gtest/gtest.h>
#include "../../../op_host/moe_init_routing_quant_v2_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

struct MoeInitRoutingQuantV2CompileInfo {};

class MoeInitRoutingQuantV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeInitRoutingQuantV2Tiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeInitRoutingQuantV2Tiling TearDown" << std::endl;
    }
};

gert::TilingContextPara RunNormalCase(int64_t N, int64_t H, int64_t K, int64_t activeNum, int64_t C, int64_t E,
                                      int64_t dropPadMode, int64_t countFlag, bool tokenFlag, int64_t quantMode,
                                      int64_t dqFlag, ge::DataType optionalDt, int64_t optionalDtypePosi)
{
    MoeInitRoutingQuantV2CompileInfo compileInfo;
    // 根据 optionalDtypePosi 确定数据类型
    ge::DataType dtScale = optionalDtypePosi == 0 ? optionalDt : ge::DT_FLOAT;
    ge::DataType dtOffset = optionalDtypePosi == 1 ? optionalDt : ge::DT_FLOAT;
    ge::DataType dtDynamic = optionalDtypePosi == 2 ? optionalDt : ge::DT_FLOAT;
    ge::DataType dtOut = optionalDtypePosi == 3 ? optionalDt : ge::DT_INT8;

    // 计算输入形状
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    // x: [N, H]
    inputs.emplace_back(gert::StorageShape({N, H}, {N, H}), ge::DT_FLOAT16, ge::FORMAT_ND);
    // expert_idx: [N, K]
    inputs.emplace_back(gert::StorageShape({N, K}, {N, K}), ge::DT_INT32, ge::FORMAT_ND);

    // scale 形状根据 quantMode 变化
    if (quantMode == 0) {
        // 静态量化: [1]
        inputs.emplace_back(gert::StorageShape({1}, {1}), dtScale, ge::FORMAT_ND);
    } else {
        if (dqFlag == 0) {
            // 动态量化: [E, H]
            inputs.emplace_back(gert::StorageShape({E, H}, {E, H}), dtScale, ge::FORMAT_ND);
        } else {
            // 动态量化: [1, H]
            inputs.emplace_back(gert::StorageShape({1, H}, {1, H}), dtScale, ge::FORMAT_ND);
        }
    }

    // offset 形状根据 quantMode 变化
    if (quantMode == 0) {
        // 静态量化: [1]
        inputs.emplace_back(gert::StorageShape({1}, {1}), dtOffset, ge::FORMAT_ND);
    } else {
        if (dqFlag == 0) {
            // 动态量化: [E, H]
            inputs.emplace_back(gert::StorageShape({E, H}, {E, H}), dtOffset, ge::FORMAT_ND);
        } else {
            // 动态量化: [1, H]
            inputs.emplace_back(gert::StorageShape({1, H}, {1, H}), dtOffset, ge::FORMAT_ND);
        }
    }

    // 计算输出形状
    std::vector<gert::TilingContextPara::TensorDescription> outputs;

    // expanded_x (形状根据 dropPadMode 变化)
    if (dropPadMode == 0) {
        int64_t first_dim = N * K;
        if (activeNum > 0 && activeNum < first_dim) {
            first_dim = activeNum;
        }
        // [first_dim, H]
        outputs.emplace_back(gert::StorageShape({first_dim, H}, {first_dim, H}), dtOut, ge::FORMAT_ND);
    } else {
        // [E, C, H]
        outputs.emplace_back(gert::StorageShape({E, C, H}, {E, C, H}), dtOut, ge::FORMAT_ND);
    }
    // expanded_row_idx [N*K]
    outputs.emplace_back(gert::StorageShape({N * K}, {N * K}), ge::DT_INT32, ge::FORMAT_ND);
    // expert_tokens_count_or_cumsum [E]
    outputs.emplace_back(gert::StorageShape({E}, {E}), ge::DT_INT32, ge::FORMAT_ND);

    // expert_tokens_before_capacity [E]
    outputs.emplace_back(gert::StorageShape({E}, {E}), ge::DT_INT32, ge::FORMAT_ND);
    // dynamic_quant_scale (形状根据 dropPadMode 变化)
    if (dropPadMode == 0) {
        int64_t first_dim = N * K;
        if (activeNum > 0 && activeNum < first_dim) {
            first_dim = activeNum;
        }
        // [first_dim]
        outputs.emplace_back(gert::StorageShape({first_dim}, {first_dim}), dtDynamic, ge::FORMAT_ND);
    } else {
        // [E * C]
        outputs.emplace_back(gert::StorageShape({E * C}, {E * C}), dtDynamic, ge::FORMAT_ND);
    }
    // 设置属性
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(activeNum)},
        {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(C)},
        {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(E)},
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dropPadMode)},
        {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(countFlag)},
        {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(tokenFlag)},
        {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantMode)}};

    // 创建 TilingContextPara
    return gert::TilingContextPara("MoeInitRoutingQuantV2", inputs, outputs, attrs, &compileInfo);
}
// 单核+静态quant+drop  10100
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_01)
{
    auto tilingContextPara = RunNormalCase(8, 30, 6, 0, 6, 8, 1, 0, true, 0, 0, ge::DT_FLOAT, 0);
    uint64_t expectTilingKey = 10100;
    string expectTilingData = "64 8 30 6 6 8 1 0 1 0 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 48 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 单核+静态quant+dropless  20000
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_02)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/80, /*H=*/3000, /*K=*/60,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 20000;
    string expectTilingData =
        "64 80 3000 60 6 8 0 1 0 0 0 0 1 4800 1 4800 4800 4800 1 4800 4800 8160 0 2040 64 0 75 75 75 75 75 75 0 0 0 0 "
        "0 64 0 75 75 75 75 75 75 1 1 3000 3000 1 64 4800 75 75 75 75 75 75 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {16931360};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 单核+动态quant+drop  11100
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_03)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 11100;
    string expectTilingData = "64 8 30 6 6 8 1 0 1 2 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 48 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 单核+动态quant+dropless  11000
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_04)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/80, /*H=*/3000, /*K=*/60,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 21000;
    string expectTilingData =
        "64 80 3000 60 6 8 0 1 0 2 0 0 1 4800 1 4800 4800 4800 1 4800 4800 8160 0 2040 64 0 75 75 75 75 75 75 0 0 0 0 "
        "0 64 0 75 75 75 75 75 75 1 1 3000 3000 1 64 4800 75 75 75 75 75 75 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {16931360};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+静态quant+drop  10110
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_05)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 10110;
    string expectTilingData =
        "64 320 3000 56 200 32 1 0 1 0 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 "
        "280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {17351296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+静态quant+drop + 切H  10110
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_06)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/30000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 10110;
    string expectTilingData = "64 320 30000 56 200 32 1 0 1 0 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 "
                              "280 280 280 280 280 280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 30000 30000 1 64 "
                              "17920 280 280 280 280 280 280 1 1 21632 8368 2 ";
    std::vector<size_t> expectWorkspaces = {17351296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+静态quant+dropless  10010
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_07)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 10010;
    string expectTilingData =
        "64 320 3000 56 200 32 0 1 0 0 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 "
        "280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {17351296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+动态quant+drop  11110
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_08)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 11110;
    string expectTilingData =
        "64 320 3000 56 200 32 1 0 1 2 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 "
        "280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {17351296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+动态quant+drop + 切H 11110
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_09)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/30000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 11110;
    // 本 UT 默认平台（64 核、256KB）下，大列 shape 的实际 UB 预算超过平台上限，封顶后为 8 行/35 轮；
    // 950DT（56 核、208KB tiling 预算 + 40KB SIMT 预留）的同类 shape 按 320 行/1 轮运行（已上板验证）。
    string expectTilingData = "64 320 30000 56 200 32 1 0 1 2 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 "
                              "280 280 280 280 280 280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 17156 12844 2 64 "
                              "17920 280 8 8 280 8 8 35 35 12352 5296 3 ";
    std::vector<size_t> expectWorkspaces = {25031296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多核+动态quant+dropless  11010
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_10)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 11010;
    string expectTilingData =
        "64 320 3000 56 200 32 0 1 0 2 0 0 4 4480 1 4480 4480 4480 1 4480 4480 8160 0 2040 64 0 280 280 280 280 280 "
        "280 0 0 0 0 0 64 0 280 280 280 280 280 280 1 1 3000 3000 1 64 17920 280 280 280 280 280 280 1 1 3000 3000 1 ";
    std::vector<size_t> expectWorkspaces = {17351296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 性能模板+quant
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_11)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 20000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 0 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 性能模板+dynamic quant
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_12)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    uint64_t expectTilingKey = 21000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 2 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// failed: quant mode != 0 or 1
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_13)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/100, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// 性能模板+dynamic quant+int4
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_int4_fullload)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/1,
        /*optionalDt=*/ge::DT_INT4, /*optionalDtypePosi=*/3);

    uint64_t expectTilingKey = 21000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 1 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 性能模板+dynamic quant+int4
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_int4_fullload_scale_error)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_INT4, /*optionalDtypePosi=*/3);

    uint64_t expectTilingKey = 21000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 2 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// 性能模板+dynamic quant+int4 pad
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_int4_fullload_pad_error)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/1,
        /*optionalDt=*/ge::DT_INT4, /*optionalDtypePosi=*/3);

    uint64_t expectTilingKey = 21000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 2 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// 性能模板+quant+int4 quant
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_int4_fullload_quant_error)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/32, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/1,
        /*optionalDt=*/ge::DT_INT4, /*optionalDtypePosi=*/3);

    uint64_t expectTilingKey = 21000;
    string expectTilingData = "64 8 30 6 0 8 0 1 0 2 0 0 1 48 1 48 48 48 1 48 48 8160 0 2040 48 0 1 1 1 1 1 1 0 0 0 0 "
                              "0 48 0 1 1 1 1 1 1 1 1 30 30 1 48 32 1 1 1 1 1 1 1 1 30 30 1 ";
    std::vector<size_t> expectWorkspaces = {16779296};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_14)
{
    // 基础参数
    int64_t N = 320;
    int64_t H = 3000;
    int64_t K = 56;
    int64_t activeNum = 1000;
    int64_t C = 0;
    int64_t E = 64;
    int64_t dropPadMode = 0;
    int64_t countFlag = 1;
    bool tokenFlag = false;
    int64_t quantMode = 0;
    int64_t dqFlag = 0;
    ge::DataType optionalDt = ge::DT_FLOAT;
    int64_t optionalDtypePosi = 0;

    // 临时值
    uint64_t expectTilingKey = 0;
    string expectTilingData = "error_tiling_data";
    std::vector<size_t> expectWorkspaces = {1024};

    // 场景1: scale shape dim != 1 when quantMode = 0
    {
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({1, 2}, {1, 2});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
    }

    // 场景2: scale shape first dim != 1 when quantMode = 0
    {
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({2}, {2});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
    }

    // 场景3: offset shape dim != 1 when quantMode = 0
    {
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置正确的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({1}, {1});
        // 设置错误的 offset 形状
        tilingContextPara.inputTensorDesc_[3].shape_ = gert::StorageShape({1, 100}, {1, 100});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
    }

    // 场景4: offset shape first dim != 1 when quantMode = 0
    {
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置正确的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({1}, {1});
        // 设置错误的 offset 形状
        tilingContextPara.inputTensorDesc_[3].shape_ = gert::StorageShape({2}, {2});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
    }

    // 场景5: scale shape dim != 2 when quantMode = 1
    {
        quantMode = 1; // 切换到动态量化模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({2}, {2});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0; // 恢复默认
    }

    // 场景6: dynamic quant scale shape is not (E, H) or (1, H) when quantMode = 1
    {
        quantMode = 1; // 切换到动态量化模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({100, 3000}, {100, 3000});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0; // 恢复默认
    }

    // 场景7: dynamic quant scale shape is not (E, H) or (1, H) when quantMode = 1
    {
        quantMode = 1; // 切换到动态量化模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({1, 3456}, {1, 3456});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0; // 恢复默认
    }

    // 场景8: dynamic quant scale shape dim != 1
    {
        quantMode = 1; // 切换到动态量化模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置正确的 scale 形状
        tilingContextPara.inputTensorDesc_[2].shape_ = gert::StorageShape({1, 3000}, {1, 3000});
        // 设置错误的动态量化输出形状
        tilingContextPara.outputTensorDesc_[4].shape_ = gert::StorageShape({2, 2}, {2, 2});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0; // 恢复默认
    }

    // 场景9: dynamic quant scale shape is not (min(n*k, activeNum),) when drop pad mode = 0
    {
        quantMode = 1; // 切换到动态量化模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的动态量化输出形状
        tilingContextPara.outputTensorDesc_[4].shape_ = gert::StorageShape({10000}, {10000});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0; // 恢复默认
    }

    // 场景10: dynamic quant scale shape is not (E * C,) when drop pad mode = 1
    {
        quantMode = 1;   // 切换到动态量化模式
        dropPadMode = 1; // 切换到dropless模式
        auto tilingContextPara = RunNormalCase(N, H, K, activeNum, C, E, dropPadMode, countFlag, tokenFlag, quantMode,
                                               dqFlag, optionalDt, optionalDtypePosi);

        // 设置错误的动态量化输出形状
        tilingContextPara.outputTensorDesc_[4].shape_ = gert::StorageShape({10000}, {10000});

        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
        quantMode = 0;   // 恢复默认
        dropPadMode = 0; // 恢复默认
    }
}

// scale dtype = int32
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_15)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_INT32, /*optionalDtypePosi=*/0);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// scale dtype = int32 & quantMode = 1
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_16)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_INT32, /*optionalDtypePosi=*/0);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// offset dtype = int32
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_17)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_INT32, /*optionalDtypePosi=*/1);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// Large totalLength + large cols: triggers SrcToDst else, VMSMiddle else,
// VBS lastCoreElement>alineCeil, CapacityCompute else (cols >= MAX_COLS_ONE_LOOP)
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_19)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/3000, /*H=*/130000, /*K=*/50,
        /*activeNum=*/0, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// Large totalLength + moderate cols: triggers CapacityCompute else (cols < MAX_COLS_ONE_LOOP path)
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_20)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/40000, /*H=*/10000, /*K=*/50,
        /*activeNum=*/0, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// regBase SOC (NpuArch 3510) path in GetPlatformInfo
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_21_regbase)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/8, /*H=*/30, /*K=*/6,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    // Use Ascend950 so UT platform JSON parses CORE_NUM; NpuArch still maps to 3510 (regbase).
    tilingContextPara.socVersion_ = "Ascend950";
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// Large params, quantMode=1, dropPadMode=1: triggers SrcToDstCapacityCompute else (cols<6144)
// and GatherDynamicQuant else (cols<6144)
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_22_dynquant_large)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/20000, /*H=*/5000, /*K=*/40,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// Large params, quantMode=0, dropPadMode=1: triggers GatherQuant else (cols<MAX_COLS_ONE_LOOP)
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_23_quant_large)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/20000, /*H=*/4000, /*K=*/40,
        /*activeNum=*/0, /*C=*/6, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// quantMode=1 with no scale input: triggers smoothType=SMOOTH_NONE path
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_24_no_scale)
{
    int64_t N = 8, H = 30, K = 6, C = 6, E = 8;
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    inputs.emplace_back(gert::StorageShape({N, H}, {N, H}), ge::DT_FLOAT16, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({N, K}, {N, K}), ge::DT_INT32, ge::FORMAT_ND);
    // No scale/offset inputs - use empty shapes to make GetOptionalInputShape return null
    inputs.emplace_back(gert::StorageShape({}, {}), ge::DT_FLOAT, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({}, {}), ge::DT_FLOAT, ge::FORMAT_ND);

    std::vector<gert::TilingContextPara::TensorDescription> outputs;
    outputs.emplace_back(gert::StorageShape({E, C, H}, {E, C, H}), ge::DT_INT8, ge::FORMAT_ND);
    outputs.emplace_back(gert::StorageShape({N * K}, {N * K}), ge::DT_INT32, ge::FORMAT_ND);
    outputs.emplace_back(gert::StorageShape({E}, {E}), ge::DT_INT32, ge::FORMAT_ND);
    outputs.emplace_back(gert::StorageShape({E}, {E}), ge::DT_INT32, ge::FORMAT_ND);
    outputs.emplace_back(gert::StorageShape({E * C}, {E * C}), ge::DT_FLOAT, ge::FORMAT_ND);

    MoeInitRoutingQuantV2CompileInfo compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"active_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"expert_capacity", Ops::Transformer::AnyValue::CreateFrom<int64_t>(C)},
        {"expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(E)},
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"expert_tokens_count_or_cumsum_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"expert_tokens_before_capacity_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}};

    auto tilingContextPara = gert::TilingContextPara("MoeInitRoutingQuantV2", inputs, outputs, attrs, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, (uint64_t)-1, "", {});
}

// dynamic quant scale dtype = int32
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_18)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/320, /*H=*/3000, /*K=*/56,
        /*activeNum=*/0, /*C=*/200, /*E=*/32,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_INT32, /*optionalDtypePosi=*/2);

    // 对于错误用例，不需要检查 tilingKey 和 tilingData
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// T=0 + dropPadMode=1：空输入应通过 tiling（修复前误报 561002，
// 与 infershape 的空输入守卫对齐后应通过）
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_empty_tokens_droppad_00)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/0, /*H=*/16, /*K=*/4,
        /*activeNum=*/0, /*C=*/2, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    // 固化 tilingData：其中 srcToDstCapacity 段（1 1 1 1 1 1 0 0 16 16 1）为空输入 T=0 字段
    // 初始化（needCoreNum=0、行字段=1、perCoreLoops=0、perLoopCols/lastLoopCols=cols、colLoops=1），
    // 防止字段缺失回归导致 kernel 无法将 expandedX 全量填 0
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 10100,
                    "64 0 16 4 2 8 1 0 1 0 0 0 1 0 1 0 0 0 1 0 0 8160 0 2040 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 "
                    "0 0 16 16 1 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
                    {});
}

// 动态量化 + 空输入 + Drop/Pad：需走派生类 Tiling4SrcToDstCapacityCompute 覆盖路径，
// tiling 应通过且 srcToDstCapacity 列切分字段有效（perLoopCols/colLoops），否则 kernel 无法将
// expandedX/dynamicQuantScale 全量填 0
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_empty_tokens_droppad_dynamic_00)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/0, /*H=*/16, /*K=*/4,
        /*activeNum=*/0, /*C=*/2, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    // 固化 tilingData：走派生类 Tiling4SrcToDstCapacityCompute 覆盖路径，srcToDstCapacity 段
    // 同样包含 T=0 字段初始化，防止动态量化空输入下 kernel 无法填 0 expandedX/dynamicQuantScale
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 11100,
                    "64 0 16 4 2 8 1 0 1 2 0 0 1 0 1 0 0 0 1 0 0 8160 0 2040 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 "
                    "0 0 16 16 1 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
                    {});
}

// 非空对照：expertCapacity 大于 x 首维时仍应失败
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_capacity_exceed_tokens_fail_00)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/2, /*H=*/16, /*K=*/4,
        /*activeNum=*/0, /*C=*/3, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// T=0 边界：动态量化 + Drop/Pad，H=12288 = 2 * MAX_COLS_DYNAMIC_QUANT(6144)。
// 修复前 lastLoopCols 会被算成 0，kernel 最后一列块写入 0 字节，最后 6144 列不会被填 0。
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_empty_tokens_droppad_dynamic_boundary_00)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/0, /*H=*/12288, /*K=*/4,
        /*activeNum=*/0, /*C=*/2, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    // 固化 srcToDstCapacity 段：perLoopCols=6144、lastLoopCols=6144、colLoops=2
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 11100,
                    "64 0 12288 4 2 8 1 0 1 2 0 0 1 0 1 0 0 0 1 0 0 8160 0 2040 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 "
                    "1 1 0 0 6144 6144 2 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
                    {});
}

// T=0 边界：静态量化 + Drop/Pad，H=32752 = 2 * MAX_COLS_ONE_LOOP(16376)。
// 修复前 lastLoopCols 会被算成 0，最后 16376 列不会被填 0。
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_empty_tokens_droppad_static_boundary_00)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/0, /*H=*/32752, /*K=*/4,
        /*activeNum=*/0, /*C=*/2, /*E=*/8,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);

    // 固化 srcToDstCapacity 段：perLoopCols=16376、lastLoopCols=16376、colLoops=2
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 10100,
                    "64 0 32752 4 2 8 1 0 1 0 0 0 1 0 1 0 0 0 1 0 0 8160 0 2040 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 "
                    "1 1 0 0 16376 16376 2 0 0 0 0 0 0 0 0 0 0 0 0 0 ",
                    {});
}

// N*K > INT32_MAX：expandedRowIdx 等 int32 行索引会截断，tiling 应拒绝
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_25_nk_int32_overflow)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/300000, /*H=*/128, /*K=*/8000,
        /*activeNum=*/0, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// Drop/Pad 下 expertNum * expertCapacity > INT32_MAX：专家偏移会截断，tiling 应拒绝
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_26_expert_capacity_int32_overflow)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/2048, /*H=*/128, /*K=*/8,
        /*activeNum=*/0, /*C=*/1024, /*E=*/2097153,
        /*dropPadMode=*/1, /*countFlag=*/0, /*tokenFlag=*/true,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// A5(regBase) 超大 shape + 动态量化：gather tiling 的 perLoopRows 需受行索引缓冲预算约束，tiling 应成功
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_27_a5_large_shape_gather_cap)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/100000, /*H=*/128, /*K=*/16,
        /*activeNum=*/0, /*C=*/0, /*E=*/64,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/1, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    // A5：NpuArch 3510(regbase)，56 AIV、UB 208KB；N*K=1,600,000 进入 gather else 分支。
    // quantMode=1 才会走 Tiling4GatherDynamicQuant，覆盖新增的行索引预算封顶代码。
    tilingContextPara.socVersion_ = "Ascend950";
    tilingContextPara.coreNum_ = 56;
    tilingContextPara.ubSize_ = 212992;
    // 全量期望值中 gather 段满足：
    // perCorePerLoopRows*(perCoreLoops-1)+perCoreLastLoopRows == perCoreRows
    // 10064*(3-1)+8444 == 28572，lastCore 同理，避免整除时尾轮被算成 0
    string expectTilingData =
        "56 100000 128 16 0 64 0 1 0 2 1 0 56 28576 6 5376 1696 28320 6 4736 4640 5376 14 2048 56 0 "
        "28572 1322 810 28540 1322 778 0 0 0 0 0 56 0 28572 21440 7132 28540 21440 7100 2 2 128 128 1 "
        "56 1600000 28572 10064 8444 28540 10064 8412 3 3 128 128 1 ";
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, expectTilingData, {});
}

// 异常平台（aivNum=0）：needCoreNum 为 0，tiling 应明确失败而不是继续下发
TEST_F(MoeInitRoutingQuantV2Tiling, moe_init_routing_quant_v2_tiling_28_zero_aiv)
{
    auto tilingContextPara = RunNormalCase(
        /*N=*/2000, /*H=*/128, /*K=*/8,
        /*activeNum=*/0, /*C=*/0, /*E=*/8,
        /*dropPadMode=*/0, /*countFlag=*/1, /*tokenFlag=*/false,
        /*quantMode=*/0, /*dqFlag=*/0,
        /*optionalDt=*/ge::DT_FLOAT, /*optionalDtypePosi=*/0);
    tilingContextPara.socVersion_ = "Ascend950";
    tilingContextPara.coreNum_ = 0;
    tilingContextPara.ubSize_ = 212992;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}
