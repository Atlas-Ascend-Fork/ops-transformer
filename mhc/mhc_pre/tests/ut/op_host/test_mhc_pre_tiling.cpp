/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include <gtest/gtest.h>
#include "../../../op_host/op_tiling/arch35/mhc_pre_tiling.h"
#include "../../../op_host/op_tiling/arch35/mhc_pre_mk_wave_policy.h"
#include "../../../op_host/op_tiling/mhc_pre_membase_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class MhcPreTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MhcPreTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MhcPreTiling TearDown" << std::endl;
    }
};

template <typename Setter>
static uint32_t ReadMhcPreField(const TilingInfo& info, Setter setter)
{
    constexpr uint32_t sentinel = 0x5A5AA55AU;
    optiling::MhcPreTilingData schema;
    std::vector<uint8_t> buffer(schema.GetDataSize(), 0U);
    setter(schema, sentinel);
    schema.SaveToBuffer(buffer.data(), buffer.size());
    for (size_t offset = 0; offset + sizeof(uint32_t) <= buffer.size(); ++offset) {
        uint32_t value = 0U;
        std::memcpy(&value, buffer.data() + offset, sizeof(value));
        if (value == sentinel) {
            if (info.tilingData == nullptr || offset + sizeof(value) > info.tilingDataSize) {
                ADD_FAILURE() << "Tiling field exceeds serialized data: " << offset;
                return 0U;
            }
            std::memcpy(&value, info.tilingData.get() + offset, sizeof(value));
            return value;
        }
    }
    ADD_FAILURE() << "Tiling field missing from schema";
    return 0U;
}

template <typename T>
static string TilingData2Str(void* buf, size_t size)
{
    string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

static string MakeAscend950SocInfo(uint32_t cubeCoreCnt, uint32_t vectorCoreCnt)
{
    return R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,)"
           R"( "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,)"
           R"( "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432,)"
           R"( "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,)"
           R"( "CORE_NUM": )" +
           std::to_string(cubeCoreCnt) + R"(, "cube_core_cnt": )" + std::to_string(cubeCoreCnt) +
           R"(, "vector_core_cnt": )" + std::to_string(vectorCoreCnt) + R"(, "socVersion":"Ascend950"} })";
}

static string MakeAscend950SocInfo(uint32_t cubeCoreCnt)
{
    return MakeAscend950SocInfo(cubeCoreCnt, cubeCoreCnt * 2);
}

// A2 (Ascend910B, NpuArch=2201)：非regbase，走membase tiling路径
// 硬件参数对齐真实Ascend910B（参照FA arch22 UT compileInfo）：UB 192KiB、L2 192MiB、
// fix_pipe_l0c2out=true（membase stage1的mm1为DT_FLOAT矩阵乘，依赖FP32写出能力，
// 照抄950模板的false会导致MatmulApiTiling::GetTiling失败→tiling整体失败）
static string MakeAscend910BSocInfo(uint32_t cubeCoreCnt, uint32_t vectorCoreCnt)
{
    return R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": true,)"
           R"( "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,)"
           R"( "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 196608, "L2_SIZE": 201326592,)"
           R"( "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,)"
           R"( "CORE_NUM": )" +
           std::to_string(cubeCoreCnt) + R"(, "cube_core_cnt": )" + std::to_string(cubeCoreCnt) +
           R"(, "vector_core_cnt": )" + std::to_string(vectorCoreCnt) + R"(, "socVersion":"Ascend910B"} })";
}

/*
 * 测试用例1：B=1，S=1，n=4，d=1，x的数据类型为bf16
 * alpha的值为[0.1, 0.1, 0.1]，norm_eps值为0.000001，hc_eps值为0.000001
 * 预期结果：失败
 */
TEST_F(MhcPreTiling, Ut_Check_Case01_B1_S1_n4_d1_BF16)
{
    uint32_t B = 1;
    uint32_t S = 1;
    uint32_t n = 4;
    uint32_t d = 1;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 4
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.1f, 0.1f, 0.1f}; // alpha = [0.1, 0.1, 0.1]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {
            {{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},                  // x
            {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}, // phi
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},                                   // alpha (fixed size 3)
            {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // bias
            {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}                      // gamma (optional)
        },
        {
            {{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},                // hin
            {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},               // h_post
            {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},         // h_res
            {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // inv_rms (optional)
            {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND}, // h_mix (optional)
            {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}                // h_pre (optional)
        },
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/*
 * 测试用例2：B=1，S=1，n=6，d=65535，x的数据类型为float16
 * alpha的值为[1.0, 1.0, 1.0]，norm_eps值为20.0，hc_eps值为200
 * 预期结果：失败
 */
TEST_F(MhcPreTiling, Ut_Check_Case02_B1_S1_n6_d65535_FP16)
{
    uint32_t B = 1;
    uint32_t S = 1;
    uint32_t n = 6;
    uint32_t d = 65535;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 393210
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.5f, 0.5f, 0.5f}; // alpha = [0.5, 0.5, 0.5]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/*
 * 测试用例3：B=65535，S=1，n=8，d=1，x的数据类型为bf16
 * alpha的值为[3.0, 0.3, 0.03]，norm_eps值为1024.0，hc_eps值为2
 * 预期结果：失败
 */
TEST_F(MhcPreTiling, Ut_Check_Case03_B65535_S1_n8_d1_BF16)
{
    uint32_t B = 65535;
    uint32_t S = 1;
    uint32_t n = 8;
    uint32_t d = 1;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 8
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.3f, -0.3f, -0.3f}; // alpha = [-0.3, -0.3, -0.3]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/*
 * 测试用例4：B=2，S=4096，n=4，d=1536，x的数据类型为bf16
 * alpha的值为[0.5, 0.5, 0.5]，norm_eps值为3.0，hc_eps值为200
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case04_B2_S4096_n4_d1536_BF16)
{
    uint32_t B = 2;
    uint32_t S = 4096;
    uint32_t n = 4;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.2f, 0.2f, 0.2f}; // alpha = [0.2, 0.2, 0.2]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例5：B=2，S=4096，n=6，d=2048，x的数据类型为float16
 * alpha的值为[3.0, 10.0, 100.0]，norm_eps值为1.0，hc_eps值为20
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case05_B2_S4096_n6_d2048_FP16)
{
    uint32_t B = 2;
    uint32_t S = 4096;
    uint32_t n = 6;
    uint32_t d = 2048;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 12288
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.6f, 0.6f, 0.6f}; // alpha = [0.6, 0.6, 0.6]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例6：B=2，S=4096，n=8，d=6144，x的数据类型为bf16
 * alpha的值为[0.5, 0.5, 0.5]，norm_eps值为3.0，hc_eps值为200
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case06_B2_S4096_n8_d6144_BF16)
{
    uint32_t B = 2;
    uint32_t S = 4096;
    uint32_t n = 8;
    uint32_t d = 6144;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 49152
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.5f, -0.5f, -0.5f}; // alpha = [-0.5, -0.5, -0.5]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例7：B=256，S=1024，n=4，d=2048，x的数据类型为bf16
 * alpha的值为[0.2, 1.5, 100.0]，norm_eps值为50.0，hc_eps值为1000
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case07_B256_S1024_n4_d2048_BF16)
{
    uint32_t B = 256;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t d = 2048;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 8192
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.3f, 0.3f, 0.3f}; // alpha = [0.3, 0.3, 0.3]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例8：B=20，S=4096，n=6，d=1024，x的数据类型为float16
 * alpha的值为[10.0, 5.0, 20.0]，norm_eps值为60.0，hc_eps值为384
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case08_B20_S4096_n6_d1024_FP16)
{
    uint32_t B = 20;
    uint32_t S = 4096;
    uint32_t n = 6;
    uint32_t d = 1024;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.7f, 0.7f, 0.7f}; // alpha = [0.7, 0.7, 0.7]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例9：B=8，S=512，n=8，d=768，x的数据类型为float16
 * alpha的值为[0.8, 0.8, 0.8]，norm_eps值为0.00001，hc_eps值为100
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case09_B8_S512_n8_d768_FP16)
{
    uint32_t B = 8;
    uint32_t S = 512;
    uint32_t n = 8;
    uint32_t d = 768;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.2f, -0.2f, -0.2f}; // alpha = [-0.2, -0.2, -0.2]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例10：B=32，S=256，n=4，d=512，x的数据类型为bf16
 * alpha的值为[1.2, 1.5, 2.0]，norm_eps值为0.000001，hc_eps值为500
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case10_B32_S256_n4_d512_BF16)
{
    uint32_t B = 32;
    uint32_t S = 256;
    uint32_t n = 4;
    uint32_t d = 512;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 2048
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.4f, 0.4f, 0.4f}; // alpha = [0.4, 0.4, 0.4]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例11：B=1，S=8192，n=6，d=256，x的数据类型为float16
 * alpha的值为[0.3, 0.3, 0.3]，norm_eps值为0.1，hc_eps值为50
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case11_B1_S8192_n6_d256_FP16)
{
    uint32_t B = 1;
    uint32_t S = 8192;
    uint32_t n = 6;
    uint32_t d = 256;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 1536
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.8f, 0.8f, 0.8f}; // alpha = [0.8, 0.8, 0.8]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例12：B=128，S=64，n=8，d=1024，x的数据类型为bf16
 * alpha的值为[2.5, 3.0, 3.5]，norm_eps值为0.01，hc_eps值为300
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case12_B128_S64_n8_d1024_BF16)
{
    uint32_t B = 128;
    uint32_t S = 64;
    uint32_t n = 8;
    uint32_t d = 1024;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 8192
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.4f, -0.4f, -0.4f}; // alpha = [-0.4, -0.4, -0.4]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例13：B=4，S=2048，n=4，d=3072，x的数据类型为float16
 * alpha的值为[1.0, 2.0, 3.0]，norm_eps值为10.0，hc_eps值为150
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case13_B4_S2048_n4_d3072_FP16)
{
    uint32_t B = 4;
    uint32_t S = 2048;
    uint32_t n = 4;
    uint32_t d = 3072;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 12288
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.15f, 0.15f, 0.15f}; // alpha = [0.15, 0.15, 0.15]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例14：B=16，S=1024，n=6，d=128，x的数据类型为bf16
 * alpha的值为[0.1, 1.0, 10.0]，norm_eps值为0.001，hc_eps值为1000
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case14_B16_S1024_n6_d128_BF16)
{
    uint32_t B = 16;
    uint32_t S = 1024;
    uint32_t n = 6;
    uint32_t d = 128;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 768
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.65f, 0.65f, 0.65f}; // alpha = [0.65, 0.65, 0.65]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例15：B=64，S=128，n=8，d=4096，x的数据类型为float16
 * alpha的值为[5.0, 5.0, 5.0]，norm_eps值为100.0，hc_eps值为50
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case15_B64_S128_n8_d4096_FP16)
{
    uint32_t B = 64;
    uint32_t S = 128;
    uint32_t n = 8;
    uint32_t d = 4096;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 32768
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.35f, -0.35f, -0.35f}; // alpha = [-0.35, -0.35, -0.35]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例16：B=2，S=32768，n=4，d=512，x的数据类型为bf16
 * alpha的值为[0.01, 0.1, 1.0]，norm_eps值为0.5，hc_eps值为800
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case16_B2_S32768_n4_d512_BF16)
{
    uint32_t B = 2;
    uint32_t S = 32768;
    uint32_t n = 4;
    uint32_t d = 512;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 2048
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.25f, 0.25f, 0.25f}; // alpha = [0.25, 0.25, 0.25]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例17：B=48，S=512，n=6，d=2048，x的数据类型为float16
 * alpha的值为[0.2, 0.4, 0.8]，norm_eps值为5.0，hc_eps值为250
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case17_B48_S512_n6_d2048_FP16)
{
    uint32_t B = 48;
    uint32_t S = 512;
    uint32_t n = 6;
    uint32_t d = 2048;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 12288
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.75f, 0.75f, 0.75f}; // alpha = [0.75, 0.75, 0.75]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例18：B=12，S=1536，n=8，d=1536，x的数据类型为bf16
 * alpha的值为[1.5, 2.5, 4.0]，norm_eps值为2.0，hc_eps值为120
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case18_B12_S1536_n8_d1536_BF16)
{
    uint32_t B = 12;
    uint32_t S = 1536;
    uint32_t n = 8;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 12288
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {-0.25f, -0.25f, -0.25f}; // alpha = [-0.25, -0.25, -0.25]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例19：B=1，S=1，n=4，d=128，x的数据类型为float16
 * alpha的值为[0.05, 0.05, 0.05]，norm_eps值为0.1，hc_eps值为100
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case19_B1_S1_n4_d128_FP16)
{
    uint32_t B = 1;
    uint32_t S = 1;
    uint32_t n = 4;
    uint32_t d = 128;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 512
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.35f, 0.35f, 0.35f}; // alpha = [0.35, 0.35, 0.35]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例20：B=1024，S=32，n=6，d=768，x的数据类型为bf16
 * alpha的值为[0.7, 0.7, 0.7]，norm_eps值为0.001，hc_eps值为600
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case20_B1024_S32_n6_d768_BF16)
{
    uint32_t B = 1024;
    uint32_t S = 32;
    uint32_t n = 6;
    uint32_t d = 768;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 4608
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.85f, 0.85f, 0.85f}; // alpha = [0.85, 0.85, 0.85]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例21：t = 1024，n=6，d=768，x的数据类型为bf16
 * alpha的值为[0.85, 0.85, 0.85]，norm_eps值为0.000001，hc_eps值为0.000001
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case21_T1024_n6_d768_BF16)
{
    uint32_t T = 1024;
    uint32_t n = 6;
    uint32_t d = 768;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 4608
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.85f, 0.85f, 0.85f}; // alpha = [0.85, 0.85, 0.85]
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{T, n, d}, {T, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{T, d}, {T, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, phi_dim0}, {T, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}
/*
 * 测试用例22：B=2，S=4096，n=4，d=1536，x的数据类型为bf16，gamma为空（可选输入）
 * alpha的值为[0.2, 0.2, 0.2]，norm_eps值为0.000001，hc_eps值为0.000001
 * 预期结果：成功
 * 说明：gamma为可选输入，此用例测试gamma为空时的正确性
 */
TEST_F(MhcPreTiling, Ut_Check_Case22_B2_S4096_n4_d1536_NoGamma)
{
    uint32_t B = 2;
    uint32_t S = 4096;
    uint32_t n = 4;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.2f, 0.2f, 0.2f};
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    // 不包含gamma输入，只有4个输入：x, phi, alpha, bias（gamma为可选输入，此处不填）
    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {
            {{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},                  // x
            {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}, // phi
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},                                   // alpha (fixed size 3)
            {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND}                      // bias
        },
        {
            {{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},                // hin
            {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},               // h_post
            {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},         // h_res
            {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // inv_rms (optional)
            {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND}, // h_mix (optional)
            {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}                // h_pre (optional)
        },
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例23：outFlag=1，SPLIT_BS模式，BSND layout
 * B=2，S=4096，n=4，d=1536，x的数据类型为bf16
 * totalLength=8192 > 512 → SPLIT_BS
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case23_OutFlag1_SplitBS_BSND_BF16)
{
    uint32_t B = 2;
    uint32_t S = 4096;
    uint32_t n = 4;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.3f, 0.3f, 0.3f};
    uint32_t outFlag = 1;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例24：outFlag=1，M-K 模式，BSND layout
 * B=1，S=64，n=6，d=2048，x的数据类型为float16
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case24_OutFlag1_Mk_BSND_FP16)
{
    uint32_t B = 1;
    uint32_t S = 64;
    uint32_t n = 6;
    uint32_t d = 2048;
    uint32_t phi_dim0 = n * n + 2 * n; // 48
    uint32_t phi_dim1 = n * d;         // 12288
    uint32_t bias_dim = n * n + 2 * n; // 48
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.5f, 0.5f, 0.5f};
    uint32_t outFlag = 1;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例25：outFlag=1，SPLIT_BS模式，TND layout
 * T=1024，n=4，d=1536，x的数据类型为bf16
 * totalLength=1024 > 512 → SPLIT_BS
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case25_OutFlag1_SplitBS_TND_BF16)
{
    uint32_t T = 1024;
    uint32_t n = 4;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.4f, 0.4f, 0.4f};
    uint32_t outFlag = 1;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{T, n, d}, {T, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{T, d}, {T, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, phi_dim0}, {T, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例26：outFlag=1，M-K 模式，TND layout
 * T=256，n=8，d=768，x的数据类型为float16
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case26_OutFlag1_Mk_TND_FP16)
{
    uint32_t T = 256;
    uint32_t n = 8;
    uint32_t d = 768;
    uint32_t phi_dim0 = n * n + 2 * n; // 80
    uint32_t phi_dim1 = n * d;         // 6144
    uint32_t bias_dim = n * n + 2 * n; // 80
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.6f, 0.6f, 0.6f};
    uint32_t outFlag = 1;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{T, n, d}, {T, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{T, d}, {T, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, phi_dim0}, {T, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 2;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * 测试用例27：outFlag=1，长序列 totalLength>65536，BSND layout
 * B=1，S=70000，n=4，d=512，x的数据类型为bf16
 * totalLength=70000 > 65536 → SPLIT_BS
 * 预期结果：成功
 */
TEST_F(MhcPreTiling, Ut_Check_Case27_OutFlag1_LongSeq_BSND_BF16)
{
    uint32_t B = 1;
    uint32_t S = 70000;
    uint32_t n = 4;
    uint32_t d = 512;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 2048
    uint32_t bias_dim = n * n + 2 * n; // 24
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    float alpha[3] = {0.5f, 0.5f, 0.5f};
    uint32_t outFlag = 1;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}
/*
 * N=4 with residual and gamma: M=12288 now uses weight reuse.
 * The M8/K4 grid writes four N24 projection groups and 24 RMS groups.
 */
TEST_F(MhcPreTiling, Ut_Check_BasicApi_N4_WeightReuse_HasResi_Gamma)
{
    uint32_t B = 3;
    uint32_t S = 4096;
    uint32_t n = 4;
    uint32_t d = 1536;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    const size_t projectionBytes = 4U * B * S * phi_dim0 * sizeof(float);
    const size_t rmsBytes = (phi_dim1 / 256U) * B * S * sizeof(float);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 20U * 1024U * 1024U + projectionBytes + rmsBytes);
}

/*
 * Low-api fast path: N=6, SPLIT_BS.
 */
TEST_F(MhcPreTiling, Ut_Check_BasicApi_N6_SplitBS)
{
    uint32_t B = 3;
    uint32_t S = 4096;
    uint32_t n = 6;
    uint32_t d = 1024;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 0;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);
}

/*
 * BS outFlag=0 consumes the projection in UB even when a core processes multiple M blocks.
 */
TEST_F(MhcPreTiling, Ut_Check_BasicApi_N8_LongM_Workspace)
{
    uint32_t B = 1;
    uint32_t S = 65537;
    uint32_t n = 8;
    uint32_t d = 32;
    uint32_t phiDim0 = n * n + 2 * n;
    uint32_t phiDim1 = n * d;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, phiDim0}, {B, S, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
                                              &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    constexpr size_t systemWorkspaceSize = 20U * 1024U * 1024U;
    EXPECT_EQ(tilingInfo.workspaceSizes[0], systemWorkspaceSize);
}

/*
 * A2 membase路径（issue 7730回归）：最小shape bs=1, n=4, D=128。
 * workspace必须为精确值 = 系统预留20MiB(对齐arch35路径) + xCast段 + invRms段 + hcBeforeNorm段，
 * 不允许出现与输入无关的常量地板（历史上曾无条件叠加16MiB+128MiB=144MiB）。
 */
TEST_F(MhcPreTiling, Ut_Check_Membase_Workspace_MinShape)
{
    uint32_t B = 1;
    uint32_t S = 1;
    uint32_t n = 4;
    uint32_t d = 128;
    uint32_t phi_dim0 = n * n + 2 * n; // 24
    uint32_t phi_dim1 = n * d;         // 512
    uint32_t bias_dim = phi_dim0;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 0;

    optiling::MhcPreMembaseCompileInfo compileInfo = {};
    uint32_t cubeCoreCnt = 24;
    uint32_t vectorCoreCnt = 48;

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{n, d}, {n, d}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend910B", cubeCoreCnt, 262144, 4096, MakeAscend910BSocInfo(cubeCoreCnt, vectorCoreCnt));

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo))
        << "membase tiling failed: check Ascend910B mock socInfoString and arch routing";
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());

    // 与mhc_pre_membase_tiling.cpp CalcStage1Tiling的公式保持一致
    constexpr size_t membaseSystemWorkspaceSize = 20U * 1024U * 1024U;
    int64_t ncSize = static_cast<int64_t>(n) * d;
    int64_t xCastWsSize = 32 * static_cast<int64_t>(vectorCoreCnt) * 2 * ncSize * static_cast<int64_t>(sizeof(float));
    int64_t invRmsWsSize = static_cast<int64_t>(B) * S * sizeof(float);
    int64_t hcBeforeNormWsSize = static_cast<int64_t>(B) * S * phi_dim0 * sizeof(float);
    size_t expectWorkspace = membaseSystemWorkspaceSize + static_cast<size_t>(xCastWsSize) +
                             static_cast<size_t>(invRmsWsSize) + static_cast<size_t>(hcBeforeNormWsSize);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], expectWorkspace);
    // 上界断言（issue建议）：系统预留20MiB + xCast段6MiB(D=128) + 2MiB裕量，
    // 若常量地板（如历史上144MiB）回归则在此被拦截
    EXPECT_LE(tilingInfo.workspaceSizes[0], membaseSystemWorkspaceSize + 8U * 1024U * 1024U);
    // power + resi → tilingKey 10
    EXPECT_EQ(tilingInfo.tilingKey, 10);
}

/*
 * A2 membase路径：out_flag=1（needGrad）时 invRms/hcBeforeNorm 直写输出张量，
 * workspace仅含系统预留 + xCast段。
 */
TEST_F(MhcPreTiling, Ut_Check_Membase_Workspace_NeedGrad)
{
    uint32_t B = 1;
    uint32_t S = 1;
    uint32_t n = 4;
    uint32_t d = 128;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 1;

    optiling::MhcPreMembaseCompileInfo compileInfo = {};
    uint32_t cubeCoreCnt = 24;
    uint32_t vectorCoreCnt = 48;

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{n, d}, {n, d}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend910B", cubeCoreCnt, 262144, 4096, MakeAscend910BSocInfo(cubeCoreCnt, vectorCoreCnt));

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo))
        << "membase tiling failed: check Ascend910B mock socInfoString and arch routing";
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    constexpr size_t membaseSystemWorkspaceSize = 20U * 1024U * 1024U;
    int64_t ncSize = static_cast<int64_t>(n) * d;
    int64_t xCastWsSize = 32 * static_cast<int64_t>(vectorCoreCnt) * 2 * ncSize * static_cast<int64_t>(sizeof(float));
    size_t expectWorkspace = membaseSystemWorkspaceSize + static_cast<size_t>(xCastWsSize);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], expectWorkspace);
}

/*
 * M-K performance template probe: totalLength=1024, N=4, D=5120.
 * The Ascend950 selector routes this shape to M128/K256 weight reuse with wave postprocessing.
 */
TEST_F(MhcPreTiling, Ut_Check_MK_N4_M1024_D5120_HasResi)
{
    uint32_t B = 1;
    uint32_t S = 1024;
    uint32_t n = 4;
    uint32_t d = 5120;
    uint32_t phi_dim0 = n * n + 2 * n;
    uint32_t phi_dim1 = n * d;
    uint32_t bias_dim = phi_dim0;
    float normEps = 0.000001f;
    float hcEps = 0.000001f;
    uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phi_dim0, phi_dim1}, {phi_dim0, phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{bias_dim}, {bias_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phi_dim1}, {phi_dim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, phi_dim0}, {B, S, phi_dim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    int64_t expectTilingKey = 3;
    string expectTilingDataStr = "";
    std::vector<size_t> expectWorkspaces = {};

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces, 0,
                    TilingData2Str<int32_t>);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    auto readField = [&](auto setter) { return ReadMhcPreField(tilingInfo, setter); };
    uint32_t mDim = readField([](auto& data, uint32_t value) { data.set_cubeBlockDimM(value); });
    uint32_t kDim = readField([](auto& data, uint32_t value) { data.set_cubeBlockDimK(value); });
    uint32_t splitK = readField([](auto& data, uint32_t value) { data.set_multCoreSplitKSize(value); });
    uint32_t mL1Size = readField([](auto& data, uint32_t value) { data.set_mL1Size(value); });
    uint32_t kL1Size = readField([](auto& data, uint32_t value) { data.set_kL1Size(value); });
    uint32_t kUbSize = readField([](auto& data, uint32_t value) { data.set_kUbSize(value); });
    uint32_t mmOffset = readField([](auto& data, uint32_t value) { data.set_mkWorkspaceMmOffset(value); });
    uint32_t finalOffset = readField([](auto& data, uint32_t value) { data.set_mkWorkspaceFinalOffset(value); });
    uint32_t mkUseGmStage = readField([](auto& data, uint32_t value) { data.set_mkUseGmStage(value); });
    uint32_t stage2UsedAivNum = readField([](auto& data, uint32_t value) { data.set_stage2UsedAivNum(value); });
    uint32_t stage2RowsPerCore = readField([](auto& data, uint32_t value) { data.set_stage2RowsPerCore(value); });

    auto ceilDiv = [](uint32_t value, uint32_t divisor) -> uint32_t { return (value + divisor - 1U) / divisor; };
    auto roundUp = [&ceilDiv](uint32_t value, uint32_t align) -> uint32_t { return ceilDiv(value, align) * align; };
    constexpr uint32_t expectedMDim = 2U;
    constexpr uint32_t expectedKDim = 16U;
    constexpr uint32_t partialK = 256U;
    constexpr uint32_t expectedSplitK = 1280U;
    const uint32_t expectedGroups = expectedKDim * ceilDiv(expectedSplitK, partialK);
    const uint32_t projectionBytes = expectedGroups * B * S * 32U * sizeof(float);
    EXPECT_EQ(tilingInfo.blockNum, expectedMDim * expectedKDim);
    EXPECT_EQ(mDim, expectedMDim);
    EXPECT_EQ(kDim, expectedKDim);
    EXPECT_EQ(splitK, expectedSplitK);
    EXPECT_EQ(mL1Size, 128U);
    EXPECT_EQ(kL1Size, 256U);
    EXPECT_EQ(kUbSize, 256U);
    EXPECT_EQ(mmOffset, 0U);
    EXPECT_EQ(finalOffset, roundUp(projectionBytes, 512U));
    EXPECT_EQ(mkUseGmStage, 4U);
    EXPECT_EQ(stage2UsedAivNum, 64U);
    EXPECT_EQ(stage2RowsPerCore, 16U);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    const size_t rmsBytes = (phi_dim1 / 256U) * B * S * sizeof(float);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 20U * 1024U * 1024U + projectionBytes + rmsBytes);
}

TEST_F(MhcPreTiling, Ut_Check_InvalidAlphaRank)
{
    constexpr uint32_t T = 1;
    constexpr uint32_t n = 4;
    constexpr uint32_t d = 256;
    constexpr uint32_t phiDim0 = n * n + 2 * n;
    constexpr uint32_t phiDim1 = n * d;
    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{T, n, d}, {T, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{3, 1}, {3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{T, d}, {T, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, phiDim0}, {T, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)}},
                                              &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcPreTiling, Ut_Check_InvalidAlphaShape)
{
    constexpr uint32_t T = 1;
    constexpr uint32_t n = 4;
    constexpr uint32_t d = 256;
    constexpr uint32_t phiDim0 = n * n + 2 * n;
    constexpr uint32_t phiDim1 = n * d;
    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{T, n, d}, {T, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{T, d}, {T, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, phiDim0}, {T, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)}},
                                              &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcPreTiling, Ut_Check_InvalidXRank)
{
    constexpr uint32_t T = 1;
    constexpr uint32_t n = 4;
    constexpr uint32_t d = 256;
    constexpr uint32_t phiDim0 = n * n + 2 * n;
    constexpr uint32_t phiDim1 = n * d;
    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{T, n}, {T, n}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{T, d}, {T, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, phiDim0}, {T, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)}},
                                              &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcPreTiling, Ut_Check_InvalidHMixShape)
{
    constexpr uint32_t T = 1;
    constexpr uint32_t n = 4;
    constexpr uint32_t d = 256;
    constexpr uint32_t phiDim0 = n * n + 2 * n;
    constexpr uint32_t phiDim1 = n * d;
    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{T, n, d}, {T, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{T, d}, {T, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n, n}, {T, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T}, {T}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, phiDim1}, {T, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{T, n}, {T, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)}},
                                              &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

static bool ExecuteMhcPreRoutingTiling(const gert::TilingContextPara& param, int32_t level, int64_t outFlag,
                                       int64_t implMode, TilingInfo& info)
{
    if (level == 0) {
        return ExecuteTiling(param, info);
    }

    std::vector<std::unique_ptr<gert::Tensor>> tensorStorage;
    auto makeTensors = [&](const std::vector<gert::TilingContextPara::TensorDescription>& descs) {
        std::vector<gert::Tensor*> tensors;
        for (const auto& desc : descs) {
            auto tensor = std::make_unique<gert::Tensor>(
                desc.shape_, gert::StorageFormat(desc.format_, desc.format_, gert::ExpandDimsType()),
                gert::TensorPlacement::kOnHost, desc.dtype_, nullptr);
            tensors.push_back(tensor.get());
            tensorStorage.push_back(std::move(tensor));
        }
        return tensors;
    };
    const auto inputs = makeTensors(param.inputTensorDesc_);
    const auto outputs = makeTensors(param.outputTensorDesc_);

    fe::PlatFormInfos platform;
    platform.Init();
    const std::string cubeCores = std::to_string(param.coreNum_);
    std::map<std::string, std::string> socInfo = {{"core_type_list", "CubeCore,VectorCore"},
                                                  {"ai_core_cnt", cubeCores},
                                                  {"cube_core_cnt", cubeCores},
                                                  {"vector_core_cnt", std::to_string(param.coreNum_ * 2U)}};
    std::map<std::string, std::string> coreSpec = {{"ub_size", std::to_string(param.ubSize_)}};
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}, {"Short_SoC_version", param.socVersion_}};
    platform.SetPlatformRes("SoCInfo", socInfo);
    platform.SetPlatformRes("AICoreSpec", coreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("version", version);

    auto tilingData = gert::TilingData::CreateCap(param.tilingDataSize_);
    auto workspaces = gert::ContinuousVector::Create<size_t>(1U);
    gert::TilingContextFaker faker;
    faker.SetOpType(param.opName_)
        .NodeIoNum(inputs.size(), outputs.size())
        .InputTensors(inputs)
        .OutputTensors(outputs)
        .Attr("out_flag", outFlag)
        .Attr("norm_eps", 1e-6f)
        .Attr("hc_eps", 1e-6f)
        .Attr("op_impl_mode", implMode)
        .CompileInfo(param.compileInfo_)
        .PlatformInfo(&platform)
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaces.get()));
    faker.DeterministicLevel(level);
    auto holder = faker.Build();
    auto* context = holder.GetContext();
    if (context == nullptr) {
        return false;
    }
    const int32_t actualLevel = context->GetDeterministicLevel();
    if (actualLevel != level) {
        ADD_FAILURE() << "TilingContext deterministic level: expected " << level << ", got " << actualLevel;
        return false;
    }

    const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    const auto* opImpl = registry == nullptr ? nullptr : registry->GetOpImpl(param.opName_.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling(context) != ge::GRAPH_SUCCESS) {
        return false;
    }

    info.tilingKey = context->GetTilingKey();
    info.blockNum = context->GetBlockDim();
    const size_t workspaceCount = context->GetWorkspaceNum();
    if (workspaceCount > 0U) {
        const auto* workspaceSizes = context->GetWorkspaceSizes(workspaceCount);
        info.workspaceSizes.assign(workspaceSizes, workspaceSizes + workspaceCount);
    }
    const auto* rawTilingData = context->GetRawTilingData();
    info.tilingDataSize = rawTilingData->GetDataSize();
    info.tilingData = std::make_unique<uint8_t[]>(info.tilingDataSize);
    std::copy_n(static_cast<const uint8_t*>(rawTilingData->GetData()), info.tilingDataSize, info.tilingData.get());
    return true;
}

static void CheckMkGeneralizedTiling(uint32_t totalLength, uint32_t n, uint32_t d, int64_t expectedTilingKey,
                                     int32_t deterministicLevel = 0, bool hasResi = true, int64_t implMode = 0,
                                     uint32_t expectedSequentialPartialK = 0U, uint32_t expectedMDim = 0U,
                                     uint32_t expectedKDim = 0U)
{
    SCOPED_TRACE(::testing::Message() << "M=" << totalLength << ", N=" << n << ", D=" << d << ", mode=" << implMode
                                      << ", residual=" << hasResi << ", deterministic=" << deterministicLevel);
    uint32_t phiDim0 = hasResi ? n * n + 2U * n : 2U * n;
    uint32_t alphaDim0 = hasResi ? 3U : 2U;
    uint32_t phiDim1 = n * d;
    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara(
        "MhcPre",
        {{{{1U, totalLength, n, d}, {1U, totalLength, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{alphaDim0}, {alphaDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phiDim0}, {phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{1U, totalLength, d}, {1U, totalLength, d}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1U, totalLength, n}, {1U, totalLength, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1U, totalLength, n, n}, {1U, totalLength, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1U, totalLength}, {1U, totalLength}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1U, totalLength, phiDim0}, {1U, totalLength, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1U, totalLength, n}, {1U, totalLength, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(0.000001f)},
         {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(0.000001f)},
         {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(implMode)}},
        &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteMhcPreRoutingTiling(tilingContextPara, deterministicLevel, 0, implMode, tilingInfo));
    ASSERT_EQ(tilingInfo.tilingKey, expectedTilingKey);
    if (expectedTilingKey == 0 || expectedTilingKey == 4) {
        return;
    }
    auto readField = [&](auto setter) { return ReadMhcPreField(tilingInfo, setter); };
    uint32_t mL1Size = readField([](auto& data, uint32_t value) { data.set_mL1Size(value); });
    uint32_t kL1Size = readField([](auto& data, uint32_t value) { data.set_kL1Size(value); });
    uint32_t mDim = readField([](auto& data, uint32_t value) { data.set_cubeBlockDimM(value); });
    uint32_t kDim = readField([](auto& data, uint32_t value) { data.set_cubeBlockDimK(value); });
    uint32_t splitK = readField([](auto& data, uint32_t value) { data.set_multCoreSplitKSize(value); });
    uint32_t fusionAlign = readField([](auto& data, uint32_t value) { data.set_fusionAlign(value); });
    uint32_t stage2UsedAivNum = readField([](auto& data, uint32_t value) { data.set_stage2UsedAivNum(value); });
    uint32_t stage2RowsPerCore = readField([](auto& data, uint32_t value) { data.set_stage2RowsPerCore(value); });
    uint32_t actualImplMode = readField([](auto& data, uint32_t value) { data.set_implMode(value); });
    uint32_t mkUseGmStage = readField([](auto& data, uint32_t value) { data.set_mkUseGmStage(value); });
    EXPECT_EQ(actualImplMode, static_cast<uint32_t>(implMode));
    bool shortK = totalLength <= 256U && phiDim1 < 512U;
    const bool originalL1Stage = (implMode == 0 && totalLength >= 512U) || (n == 8U && totalLength < 1536U);
    const uint32_t expectedStage = shortK ? 3U : (!originalL1Stage && phiDim1 % 128U != 0U ? 5U : 0U);
    if (shortK) {
        EXPECT_EQ(mDim, 1U);
        uint32_t expectedSplitK = (phiDim1 + tilingInfo.blockNum - 1U) / tilingInfo.blockNum;
        ASSERT_EQ(splitK, expectedSplitK);
        EXPECT_EQ(kDim, (phiDim1 + expectedSplitK - 1U) / expectedSplitK);
        size_t projectionBytes = static_cast<size_t>(kDim) * totalLength * phiDim0 * sizeof(float);
        size_t xOffset = (projectionBytes + 511U) / 512U * 512U;
        size_t xBytes = (static_cast<size_t>(totalLength) * phiDim1 * sizeof(float) + 31U) / 32U * 32U;
        ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 20U * 1024U * 1024U + xOffset + xBytes + totalLength * sizeof(float));
    }
    const bool weightReuse = expectedTilingKey == 3 || expectedTilingKey == 7;
    if (weightReuse) {
        ASSERT_GT(kDim, 0U);
        EXPECT_EQ(mL1Size, 128U);
        EXPECT_EQ(kL1Size, 256U);
        EXPECT_EQ(splitK * kDim, phiDim1);
        EXPECT_EQ(mDim * kDim, tilingInfo.blockNum);
        const bool wave = hasResi && implMode == 0 && d >= 2048U && d <= 8192U && tilingInfo.blockNum == 32U &&
                          totalLength <= 49152U && totalLength % (mDim * 128U) == 0U && splitK >= 512U &&
                          splitK % 256U == 0U;
        EXPECT_EQ(mkUseGmStage, wave ? 4U : 2U);
        const uint32_t partialK =
            hasResi && totalLength <= 4096U ?
                (implMode == 0 ? 256U : 512U) :
                (implMode == 0 && totalLength <= 8192U ? 512U : (splitK >= 2048U ? 1024U : splitK));
        const size_t groups = kDim * ((splitK + partialK - 1U) / partialK);
        const size_t projectionBytes = groups * totalLength * (wave ? 32U : phiDim0) * sizeof(float);
        const size_t finalOffset = (projectionBytes + 511U) / 512U * 512U;
        EXPECT_EQ(readField([](auto& data, uint32_t value) { data.set_mkWorkspaceFinalOffset(value); }), finalOffset);
        ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
        const size_t rmsBytes = (phiDim1 / 256U) * totalLength * sizeof(float);
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 20U * 1024U * 1024U + finalOffset + rmsBytes);
    } else {
        EXPECT_EQ(mkUseGmStage, expectedStage);
    }
    EXPECT_EQ(kL1Size % 128U, 0U);
    EXPECT_EQ(fusionAlign % 8U, 0U);
    EXPECT_LE(static_cast<uint64_t>(kL1Size) * fusionAlign, 128U * 256U);
    if (expectedSequentialPartialK != 0U) {
        EXPECT_GE(splitK, expectedSequentialPartialK);
        EXPECT_EQ(splitK % expectedSequentialPartialK, 0U);
    }
    if (expectedMDim != 0U) {
        EXPECT_EQ(mDim, expectedMDim);
    }
    if (expectedKDim != 0U) {
        EXPECT_EQ(kDim, expectedKDim);
    }
    uint32_t expectedAivNum = static_cast<uint32_t>(tilingInfo.blockNum) * 2U;
    uint32_t expectedStage2RowsPerCore =
        std::min<uint32_t>(totalLength, std::max<uint32_t>(2U, (totalLength + expectedAivNum - 1U) / expectedAivNum));
    uint32_t expectedStage2UsedAivNum =
        std::min<uint32_t>(expectedAivNum, (totalLength + expectedStage2RowsPerCore - 1U) / expectedStage2RowsPerCore);
    EXPECT_EQ(stage2RowsPerCore, expectedStage2RowsPerCore);
    EXPECT_EQ(stage2UsedAivNum, expectedStage2UsedAivNum);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Generalized_N4_SmallM)
{
    CheckMkGeneralizedTiling(1U, 4U, 2560U, 3);
    CheckMkGeneralizedTiling(64U, 4U, 2560U, 3);
    CheckMkGeneralizedTiling(179U, 4U, 6144U, 3);
    CheckMkGeneralizedTiling(180U, 4U, 6144U, 3);
}

TEST_F(MhcPreTiling, Ut_Check_MK_ImplMode_HF32)
{
    CheckMkGeneralizedTiling(64U, 4U, 2560U, 3, 0, true, 1);
    CheckMkGeneralizedTiling(1024U, 8U, 6144U, 2, 0, true, 1);
    CheckMkGeneralizedTiling(1536U, 8U, 6144U, 2, 0, true, 1);
}

TEST_F(MhcPreTiling, Ut_Check_MK_WeightReuse_ResiAndNoResiGrid)
{
    CheckMkGeneralizedTiling(3072U, 4U, 5120U, 3, 0, true, 1, 0U, 2U, 16U);
    CheckMkGeneralizedTiling(2561U, 4U, 6144U, 7, 0, false, 0, 512U, 2U, 16U);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Generalized_N4_Boundary)
{
    CheckMkGeneralizedTiling(511U, 4U, 6144U, 3);
    CheckMkGeneralizedTiling(512U, 4U, 6144U, 3);
    CheckMkGeneralizedTiling(1536U, 4U, 6144U, 3);
    CheckMkGeneralizedTiling(2048U, 4U, 5120U, 3);
    CheckMkGeneralizedTiling(8192U, 4U, 5120U, 3);
    CheckMkGeneralizedTiling(8193U, 4U, 5120U, 3);
    CheckMkGeneralizedTiling(10240U, 4U, 5120U, 3);
    CheckMkGeneralizedTiling(10241U, 4U, 5120U, 3);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Generalized_N6_KTail)
{
    CheckMkGeneralizedTiling(1000U, 6U, 2576U, 2);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Generalized_N8_WideFusion)
{
    CheckMkGeneralizedTiling(1024U, 8U, 6144U, 2);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Generalized_NoResi)
{
    CheckMkGeneralizedTiling(129U, 6U, 2592U, 6, 0, false);
    CheckMkGeneralizedTiling(96U, 8U, 2592U, 6, 0, false);
}

TEST_F(MhcPreTiling, Ut_Check_MK_SequentialPartials_AllNAndResiModes)
{
    constexpr uint32_t sequentialPartialK = 1024U;
    for (uint32_t n : {4U, 6U, 8U}) {
        CheckMkGeneralizedTiling(2049U, n, 2576U, 2, 0, true, 0, sequentialPartialK);
        CheckMkGeneralizedTiling(2049U, n, 2576U, 6, 0, false, 0, sequentialPartialK);
        CheckMkGeneralizedTiling(2049U, n, 2576U, 2, 0, true, 1, sequentialPartialK);
        CheckMkGeneralizedTiling(2049U, n, 2576U, 6, 0, false, 1, sequentialPartialK);
    }
}

TEST_F(MhcPreTiling, Ut_Check_MK_ShortK)
{
    CheckMkGeneralizedTiling(1U, 4U, 16U, 6, 0, false);
    CheckMkGeneralizedTiling(128U, 4U, 16U, 2);
    CheckMkGeneralizedTiling(255U, 6U, 16U, 2, 0, true, 1);
    CheckMkGeneralizedTiling(256U, 8U, 16U, 2);
    CheckMkGeneralizedTiling(257U, 4U, 16U, 0);
    CheckMkGeneralizedTiling(256U, 4U, 128U, 3);
    CheckMkGeneralizedTiling(32U, 4U, 2560U, 3);
}

TEST_F(MhcPreTiling, Ut_Check_MK_DeterministicLevels)
{
    // Levels 1 and 2 select weight reuse; level 3 is checked separately for the BS route.
    CheckMkGeneralizedTiling(256U, 4U, 5120U, 3, 1);
    CheckMkGeneralizedTiling(1024U, 4U, 5120U, 3, 1);
    CheckMkGeneralizedTiling(256U, 4U, 5120U, 3, 2);
    CheckMkGeneralizedTiling(1024U, 4U, 5120U, 3, 2);
}

TEST_F(MhcPreTiling, Ut_Check_BatchConsistency_ForceSplitBs)
{
    // Batch consistency level 3 must use the BS accumulation order instead of the M-K template.
    CheckMkGeneralizedTiling(256U, 4U, 5120U, 0, 3);
}

/*
 * 控核约束：Ascend950要求aicNum:aivNum=1:2，不满足核数比的tiling必须失败。
 * 以下用例使用在1:2比例下能够tiling成功的形状(B=2,S=4096,n=4,d=1536)，
 * 仅改变cube/vector核数比，验证不满足1:2时返回GRAPH_FAILED。
 */
static void CheckCoreRatioFailure(uint32_t cubeCoreCnt, uint32_t vectorCoreCnt)
{
    constexpr uint32_t B = 2;
    constexpr uint32_t S = 4096;
    constexpr uint32_t n = 4;
    constexpr uint32_t d = 1536;
    const uint32_t phiDim0 = n * n + 2 * n;
    const uint32_t phiDim1 = n * d;
    const uint32_t biasDim = phiDim0;
    constexpr float normEps = 0.000001f;
    constexpr float hcEps = 0.000001f;
    constexpr uint32_t outFlag = 0;

    optiling::MhcPreCompileInfo compileInfo = {};

    gert::TilingContextPara tilingContextPara("MhcPre",
                                              {{{{B, S, n, d}, {B, S, n, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{phiDim0, phiDim1}, {phiDim0, phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{biasDim}, {biasDim}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{phiDim1}, {phiDim1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{B, S, d}, {B, S, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, n, n}, {B, S, n, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S}, {B, S}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, phiDim0}, {B, S, phiDim0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{B, S, n}, {B, S, n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(outFlag)},
                                               {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(normEps)},
                                               {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(hcEps)}},
                                              &compileInfo, "Ascend950", cubeCoreCnt, 262144, 4096,
                                              MakeAscend950SocInfo(cubeCoreCnt, vectorCoreCnt));

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// aicNum:aivNum = 1:1，不满足1:2，预期失败
TEST_F(MhcPreTiling, Ut_Check_CoreRatio_1to1_Fail)
{
    CheckCoreRatioFailure(32, 32);
}

// aicNum:aivNum = 1:3，不满足1:2，预期失败
TEST_F(MhcPreTiling, Ut_Check_CoreRatio_1to3_Fail)
{
    CheckCoreRatioFailure(16, 48);
}

// aicNum:aivNum = 1:4，不满足1:2，预期失败
TEST_F(MhcPreTiling, Ut_Check_CoreRatio_1to4_Fail)
{
    CheckCoreRatioFailure(32, 128);
}

// aicNum:aivNum = 2:1，vector核数不足，预期失败
TEST_F(MhcPreTiling, Ut_Check_CoreRatio_2to1_Fail)
{
    CheckCoreRatioFailure(64, 32);
}

TEST_F(MhcPreTiling, Ut_Check_MK_Part2_ControlledCores)
{
    constexpr uint32_t m = 65536U;
    constexpr uint32_t d = 2048U;
    constexpr uint32_t aic = 8U;
    optiling::MhcPreCompileInfo compileInfo = {};
    gert::TilingContextPara para("MhcPre",
                                 {{{{m, 4U, d}, {m, 4U, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{24U, 4U * d}, {24U, 4U * d}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{3U}, {3U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{24U}, {24U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{m, d}, {m, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{m, 4U}, {m, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{m, 4U, 4U}, {m, 4U, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{m}, {m}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{m, 24U}, {m, 24U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                  {{{m, 4U}, {m, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                  {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                  {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                  {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
                                 &compileInfo, "Ascend950", aic, 262144, 4096, MakeAscend950SocInfo(aic));
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 3U);
    EXPECT_EQ(info.blockNum, aic);
}

// Both modes select BF16 weight reuse for this shape. Verify the implementation mode, grid,
// and workspace layout consumed by Part2.
TEST_F(MhcPreTiling, Ut_Check_MK_Full_3072_4_5120)
{
    for (int64_t implMode : {0, 1}) {
        optiling::MhcPreCompileInfo compileInfo = {};
        gert::TilingContextPara para("MhcPre",
                                     {{{{3072, 4, 5120}, {3072, 4, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{24, 20480}, {24, 20480}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{24}, {24}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                     {{{{3072, 5120}, {3072, 5120}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3072, 4}, {3072, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3072, 4, 4}, {3072, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3072}, {3072}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3072, 24}, {3072, 24}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3072, 4}, {3072, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                     {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                      {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                      {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                      {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(implMode)}},
                                     &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        auto readField = [&](auto setter) { return ReadMhcPreField(info, setter); };
        constexpr uint32_t expectedKDim = 16U;
        EXPECT_EQ(info.tilingKey, 3U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_implMode(v); }), static_cast<uint32_t>(implMode));
        const bool wave = implMode == 0;
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mkUseGmStage(v); }), wave ? 4U : 2U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_cubeBlockDimM(v); }), 2U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_cubeBlockDimK(v); }), expectedKDim);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mL1Size(v); }), 128U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_kL1Size(v); }), 256U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_multCoreSplitKSize(v); }), 1280U);
        // FP32 saves K256 partials; HF32 saves K512 partials for M <= 4096.
        const uint32_t projectionGroups = wave ? 80U : 48U;
        const uint32_t projectionWidth = wave ? 32U : 24U;
        const size_t projectionBytes = projectionGroups * 3072U * projectionWidth * sizeof(float);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mkWorkspaceFinalOffset(v); }), projectionBytes);
        size_t rmsBytes = (20480U / 256U) * 3072U * sizeof(float);
        ASSERT_FALSE(info.workspaceSizes.empty());
        EXPECT_EQ(info.workspaceSizes[0], 20U * 1024U * 1024U + projectionBytes + rmsBytes);
    }
}

TEST_F(MhcPreTiling, Ut_Check_MK_Wave_AdaptivePartition)
{
    struct Case {
        uint32_t totalLength;
        uint32_t d;
        int64_t implMode;
        int64_t outFlag;
        uint32_t aicNum;
        uint32_t mDim;
        uint32_t kDim;
    };
    const Case cases[] = {
        {2048U, 6144U, 0, 1, 32U, 1U, 32U}, // K256 partials tie; retain the original K32 grid.
        {2048U, 6144U, 1, 1, 32U, 1U, 32U}, // HF32 keeps the original policy.
        {2048U, 6144U, 0, 0, 32U, 1U, 32U}, // Wave also supports disabled optional outputs.
        {1024U, 6144U, 0, 1, 32U, 1U, 32U}, // The policy also handles other M scales.
        {512U, 6144U, 0, 1, 32U, 1U, 32U},  // Fine partials retain K32 even with multiple waves.
        {256U, 6144U, 0, 1, 32U, 1U, 32U},  // Keep the inter-wave overlap opportunity.
        {384U, 6144U, 0, 1, 32U, 1U, 32U},  // An incomplete M256 wave is not eligible.
        {768U, 4096U, 0, 1, 32U, 1U, 32U},  // K256 partials tie, so keep the original grid.
        {2048U, 8192U, 0, 1, 32U, 1U, 32U}, // Sequential partials remove the group-count benefit.
        {4096U, 2560U, 0, 1, 32U, 4U, 8U},  // Reducing K would increase MM groups.
        {3072U, 2560U, 0, 1, 32U, 4U, 8U},  {4096U, 6144U, 0, 1, 32U, 2U, 16U}, {2048U, 5120U, 0, 1, 32U, 2U, 16U},
        {2048U, 7168U, 0, 1, 32U, 2U, 16U}, {2048U, 6144U, 0, 1, 16U, 1U, 16U}, // Other active core counts are
                                                                                // unchanged.
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << "T=" << c.totalLength << ", D=" << c.d << ", mode=" << c.implMode
                                          << ", out=" << c.outFlag << ", AIC=" << c.aicNum);
        uint32_t b = 2U;
        uint32_t s = c.totalLength / b;
        uint32_t hidden = 4U * c.d;
        optiling::MhcPreCompileInfo compileInfo = {};
        gert::TilingContextPara para("MhcPre",
                                     {{{{b, s, 4U, c.d}, {b, s, 4U, c.d}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{24U, hidden}, {24U, hidden}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3U}, {3U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{24U}, {24U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                     {{{{b, s, c.d}, {b, s, c.d}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{b, s, 4U}, {b, s, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{b, s, 4U, 4U}, {b, s, 4U, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{b, s}, {b, s}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{b, s, 24U}, {b, s, 24U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{b, s, 4U}, {b, s, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                     {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.outFlag)},
                                      {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                      {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                      {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.implMode)}},
                                     &compileInfo, "Ascend950", c.aicNum, 262144, 4096, MakeAscend950SocInfo(c.aicNum));
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        auto readField = [&](auto setter) { return ReadMhcPreField(info, setter); };
        EXPECT_EQ(info.tilingKey, 3);
        EXPECT_EQ(info.blockNum, c.aicNum);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_cubeBlockDimM(v); }), c.mDim);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_cubeBlockDimK(v); }), c.kDim);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_multCoreSplitKSize(v); }), hidden / c.kDim);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mL1Size(v); }), 128U);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_kL1Size(v); }), 256U);
        const uint32_t coreK = hidden / c.kDim;
        const bool wave = c.implMode == 0 && c.aicNum == 32U && c.totalLength % (c.mDim * 128U) == 0U && coreK >= 512U;
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mkUseGmStage(v); }), wave ? 4U : 2U);
        // Every case here has residuals and M <= 4096.
        const uint32_t partialK = c.implMode == 0 ? 256U : 512U;
        const uint32_t groups = c.kDim * ((coreK + partialK - 1U) / partialK);
        EXPECT_EQ(readField([](auto& t, uint32_t v) { t.set_mkWorkspaceFinalOffset(v); }),
                  groups * c.totalLength * (wave ? 32U : 24U) * sizeof(float));
    }
}

TEST_F(MhcPreTiling, Ut_Check_MK_WeightReuse_RoutingBoundaries)
{
    struct Case {
        uint32_t m;
        uint32_t d;
        int32_t deterministicLevel;
        uint64_t fp32Key;
        uint64_t hf32Key;
    };
    const Case cases[] = {
        {256U, 64U, 0, 2U, 2U}, // K=256 uses the short-K MK partition.
        {1U, 5120U, 0, 3U, 3U}, // Small M uses two-stage weight reuse.
        {511U, 5120U, 0, 3U, 3U},   {512U, 5120U, 0, 3U, 3U},
        {2048U, 3584U, 0, 3U, 3U},  {2049U, 5120U, 0, 3U, 3U}, // Keep MK when K parallelism is available.
        {49149U, 5120U, 0, 0U, 3U},                            // A partial M tile excludes MK wave.
        {49152U, 5120U, 0, 3U, 3U}, {49155U, 5120U, 0, 0U, 0U},
        {65536U, 5120U, 0, 0U, 0U}, {65536U, 6144U, 0, 3U, 0U}, // Ordinary BS does not get wave priority.
        {65537U, 5120U, 0, 0U, 0U}, {65536U, 5120U, 3, 0U, 0U},
    };
    for (int64_t implMode : {0, 1}) {
        for (const auto& c : cases) {
            SCOPED_TRACE(::testing::Message() << "M=" << c.m << ", D=" << c.d << ", mode=" << implMode
                                              << ", deterministic=" << c.deterministicLevel);
            uint32_t d = c.d;
            optiling::MhcPreCompileInfo compileInfo = {};
            gert::TilingContextPara para("MhcPre",
                                         {{{{c.m, 4U, d}, {c.m, 4U, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                          {{{24U, 4U * d}, {24U, 4U * d}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{3U}, {3U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{24U}, {24U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                         {{{{c.m, d}, {c.m, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                          {{{c.m, 4U}, {c.m, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{c.m, 4U, 4U}, {c.m, 4U, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{c.m}, {c.m}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{c.m, 24U}, {c.m, 24U}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{c.m, 4U}, {c.m, 4U}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                         {{"out_flag", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                          {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                          {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
                                          {"op_impl_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(implMode)}},
                                         &compileInfo, "Ascend950", 32, 262144, 4096, MakeAscend950SocInfo(32));
            TilingInfo info;
            ASSERT_TRUE(ExecuteMhcPreRoutingTiling(para, c.deterministicLevel, 1, implMode, info));
            EXPECT_EQ(info.tilingKey, implMode == 0 ? c.fp32Key : c.hf32Key);
        }
    }
}

TEST_F(MhcPreTiling, Ut_Check_MK_Wave_AdaptivePolicyGuards)
{
    using optiling::detail::SelectMhcPreMkWaveKDim;
    struct Case {
        uint64_t totalLength;
        uint64_t matK;
        uint64_t d;
        uint64_t activeCores;
        uint64_t originalKDim;
        uint64_t expectedKDim;
    };
    const Case cases[] = {
        {2048U, 24576U, 6144U, 32U, 32U, 32U},
        {768U, 16384U, 4096U, 32U, 32U, 32U},
        {256U, 24576U, 6144U, 32U, 32U, 32U},
        {384U, 24576U, 6144U, 32U, 32U, 32U},
        {2048U, 32768U, 8192U, 32U, 32U, 32U},
        {2048U, 20480U, 5120U, 32U, 16U, 16U},
        {2048U, 28672U, 7168U, 32U, 16U, 16U},
        {2048U, 24576U, 6144U, 16U, 16U, 16U},
        {4096U, 24576U, 6144U, 32U, 32U, 32U},
        {4352U, 24576U, 6144U, 32U, 32U, 16U}, // K512 partials: 64 groups become 48.
        {8192U, 24576U, 6144U, 32U, 32U, 16U},
        {0U, 24576U, 6144U, 32U, 32U, 32U},
        {2048U, 24576U, 6144U, 32U, 0U, 0U},
        {2048U, 24576U, 6144U, 32U, 24U, 24U},
        {2048U, 24576U, 6144U, 32U, 64U, 64U},
        {2048U, 24575U, 6144U, 32U, 32U, 32U},
        {2048U, 24580U, 6145U, 32U, 32U, 32U},
        {2048U, 4096U, 1024U, 32U, 32U, 32U},
        {2048U, 65536U, 16384U, 32U, 32U, 32U},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << "T=" << c.totalLength << ", D=" << c.d << ", AIC=" << c.activeCores
                                          << ", K=" << c.originalKDim);
        EXPECT_EQ(SelectMhcPreMkWaveKDim(c.totalLength, c.matK, c.d, c.activeCores, c.originalKDim), c.expectedKDim);
    }
}

TEST_F(MhcPreTiling, Ut_Check_MK_Wave_UbBudget)
{
    using optiling::detail::GetMhcPreMkWaveChunkD;
    using optiling::detail::GetMhcPreMkWaveFixedUbBytes;
    constexpr uint64_t ubBytes = 256U * 1024U;
    const uint64_t gamma7168 = GetMhcPreMkWaveFixedUbBytes(7168U, 16U, 112U, true);
    const uint64_t noGamma7168 = GetMhcPreMkWaveFixedUbBytes(7168U, 16U, 112U, false);
    EXPECT_EQ(gamma7168, 181984U);
    EXPECT_EQ(noGamma7168, 179936U);
    EXPECT_EQ(GetMhcPreMkWaveChunkD(7168U, 1792U, 256U, gamma7168, ubBytes), 3968U);
    EXPECT_EQ(GetMhcPreMkWaveChunkD(7168U, 1792U, 256U, noGamma7168, ubBytes), 4096U);
    EXPECT_EQ(GetMhcPreMkWaveChunkD(7168U, 1792U, 256U, gamma7168, gamma7168 + 2559U), 0U);
    EXPECT_EQ(GetMhcPreMkWaveChunkD(7168U, 1792U, 256U, gamma7168, gamma7168 + 2560U), 128U);
    const uint64_t gamma8192 = GetMhcPreMkWaveFixedUbBytes(8192U, 16U, 128U, true);
    EXPECT_EQ(GetMhcPreMkWaveChunkD(8192U, 2048U, 256U, gamma8192, ubBytes), 3584U);
}
