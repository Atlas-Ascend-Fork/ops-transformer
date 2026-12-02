/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <limits>

#include "../../../../op_host/compressor_grad_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// Ascend950 SoC info
std::string CompressorGrad_tiling_A5SocInfo = "{\n"
                                              "  \"hardware_info\": {\n"
                                              "    \"BT_SIZE\": 0,\n"
                                              "    \"load3d_constraints\": \"1\",\n"
                                              "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                              "    \"Intrinsic_data_move_l12ub\": true,\n"
                                              "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                              "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                              "    \"4096\": 196608,\n"
                                              "    \"L2_SIZE\": 201326592,\n"
                                              "    \"L1_SIZE\": 524288,\n"
                                              "    \"L0A_SIZE\": 65536,\n"
                                              "    \"L0B_SIZE\": 65536,\n"
                                              "    \"L0C_SIZE\": 131072,\n"
                                              "    \"vector_core_cnt\": 40,\n"
                                              "    \"cube_core_cnt\": 20,\n"
                                              "    \"socVersion\": \"Ascend950\"\n"
                                              "  }\n"
                                              "}";

// ====================================================================
// Tiling key encoding (from compressor_grad.py CompressorGradTilingKey):
//   key = (coff-1) + layout*4 + dtype*8 + enableApe*32
//   coff:      1 or 2   (2-bit field, values [1,2] map to index coff-1)
//   layout:    0=BSH  1=TH  (1-bit field)
//   dtype:     0=BF16  1=FP16  (2-bit field)
//   enableApe: 0=skip dApe  1=compute dApe  (1-bit field)
// ====================================================================

class CompressorGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "CompressorGradTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "CompressorGradTilingTest TearDown" << std::endl;
    }
};

// ====================================================================
// BSH Layout Tiling Tests
// ====================================================================

// C4A bf16: B=2, S=8, H=4096, D=512, coff=2, cmp_ratio=4
// tiling_key = 1 + 0 + 0 + 32 = 33
TEST_F(CompressorGradTilingTest, bsh_c4a_bf16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// C4A fp16: B=2, S=8, H=4096, D=512, coff=2, cmp_ratio=4
// tiling_key = 1 + 0 + 8 + 32 = 41
TEST_F(CompressorGradTilingTest, bsh_c4a_fp16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2, 2, 512}, {2, 2, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 41;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// C4Li bf16: B=2, S=8, H=2048, D=128, coff=2, cmp_ratio=4
// tiling_key = 1 + 0 + 0 + 32 = 33
TEST_F(CompressorGradTilingTest, bsh_c4li_bf16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 2048}, {2, 8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 128}, {2, 2, 128}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 128}, {2, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 128}, {2, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 2048}, {2, 8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 256}, {4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// C128A bf16: B=2, S=16, H=4096, D=512, coff=1, cmp_ratio=128
// tiling_key = 0 + 0 + 0 + 32 = 32
TEST_F(CompressorGradTilingTest, bsh_c128a_bf16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 16, 4096}, {2, 16, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{512, 4096}, {512, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{512, 4096}, {512, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 1, 512}, {2, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 1, 128, 512}, {2, 1, 128, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 1, 128, 512}, {2, 1, 128, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 16, 4096}, {2, 16, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{512, 4096}, {512, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{512, 4096}, {512, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{128, 512}, {128, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 32;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// Non-divisible S: B=1, S=6, H=2048, D=128, coff=2, cmp_ratio=4
// Sr = ceil(6/4) = 2, tiling_key = 1 + 0 + 0 + 32 = 33
TEST_F(CompressorGradTilingTest, bsh_non_divisible_s)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{1, 6, 2048}, {1, 6, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 2, 128}, {1, 2, 128}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 2, 8, 128}, {1, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 2, 8, 128}, {1, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 6, 2048}, {1, 6, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 2048}, {256, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 256}, {4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ====================================================================
// TH Layout Tiling Tests
// ====================================================================

// TH C4A bf16: T=8, H=4096, B=2, cu_seqlens=[0,4,8], D=512, coff=2, cmp_ratio=4
// For backward: dimNum(dCmpKv)==dimNum(x)==2, softmaxScore/kv are 3D
// cmpKvRows = min(T, T/cmpRatio + B) = min(8, 2+2) = 4
// tiling_key = 1 + 4 + 0 + 32 = 37
TEST_F(CompressorGradTilingTest, th_c4a_bf16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            {{{8, 4096}, {8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},       // x (T, H)
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // wgate
            {{{4, 512}, {4, 512}}, ge::DT_BF16, ge::FORMAT_ND},         // d_cmp_kv (cmpKvRows, D)
            {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},  // softmax_score (cmpKvRows, coff*cmpRatio, D)
            {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},  // kv (cmpKvRows, coff*cmpRatio, D)
            {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},                  // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                    // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                    // start_pos
        },
        {
            {{{8, 4096}, {8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},       // d_x (T, H)
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 37;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// TH with cu_seqlens first dim == 0 -> GRAPH_FAILED
// （cu_seqlens 首维 = batchSize + 1，不可能为 0；为 0 时 batchSize 会下溢）
TEST_F(CompressorGradTilingTest, err_th_empty_cu_seqlens_dim0)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            {{{8, 4096}, {8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},       // x (T, H)
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // wgate
            {{{4, 512}, {4, 512}}, ge::DT_BF16, ge::FORMAT_ND},         // d_cmp_kv
            {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},  // softmax_score
            {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},  // kv
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},                  // cu_seqlens dim0 = 0
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                    // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                    // start_pos
        },
        {
            {{{8, 4096}, {8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},       // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// TH C4A fp16: T=8, H=4096, B=2, D=512, coff=2, cmp_ratio=4
// tiling_key = 1 + 4 + 8 + 32 = 45
TEST_F(CompressorGradTilingTest, th_c4a_fp16)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{8, 4096}, {8, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 512}, {4, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 8, 512}, {4, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 4096}, {8, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 45;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ====================================================================
// Error Cases — expected FAIL
// ====================================================================

// Unsupported cmp_ratio=3 (interval check: [2, 128])
TEST_F(CompressorGradTilingTest, err_cmp_ratio_3)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// Unsupported coff=3 (only 1 and 2 supported)
TEST_F(CompressorGradTilingTest, err_coff_3)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// Unsupported headDim=256 (only 128 and 512 supported)
TEST_F(CompressorGradTilingTest, err_head_dim_256)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            {{{2, 8, 2048}, {2, 8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512, 2048}, {512, 2048}}, ge::DT_BF16, ge::FORMAT_ND}, // coff*headDim = 2*256 = 512
            {{{512, 2048}, {512, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 2, 256}, {2, 2, 256}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 2, 8, 256}, {2, 2, 8, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 2, 8, 256}, {2, 2, 8, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 8, 2048}, {2, 8, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512, 2048}, {512, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512, 2048}, {512, 2048}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4, 512}, {4, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// Unsupported hiddenSize=3000 (not 512-aligned, must be in [1024, 10240])
TEST_F(CompressorGradTilingTest, err_hidden_size_not_aligned)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 3000}, {2, 8, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 3000}, {1024, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 3000}, {1024, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 3000}, {2, 8, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 3000}, {1024, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 3000}, {1024, 3000}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// Unsupported hiddenSize=512 (below MIN_HIDDEN_SIZE=1024)
TEST_F(CompressorGradTilingTest, err_hidden_size_too_small)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 512}, {2, 8, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 512}, {256, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 512}, {256, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 128}, {2, 2, 128}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 128}, {2, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 128}, {2, 2, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 512}, {2, 8, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 512}, {256, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{256, 512}, {256, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 256}, {4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// Empty tensor: x has zero-size shape → should fail (backward does not support empty tensors)
TEST_F(CompressorGradTilingTest, err_empty_x_tensor)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{0, 8, 4096}, {0, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{0, 2, 512}, {0, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{0, 2, 8, 512}, {0, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{0, 2, 8, 512}, {0, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0, 8, 4096}, {0, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                                  {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

TEST_F(CompressorGradTilingTest, err_empty_wkv_tensor)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara("CompressorGrad",
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{0, 4096}, {0, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                                  {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// dCmpKv/softmaxScore/kv 的段数维与 ceil(S/cmp_ratio) 不一致：同步扩大到 3 也应被拒绝
TEST_F(CompressorGradTilingTest, err_bsh_segment_dim_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 3, 512}, {2, 3, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv (illegal segment dim)
            {{{2, 3, 8, 512}, {2, 3, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 3, 8, 512}, {2, 3, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0);
}

// 输出维校验：d_x 的 hiddenSize 维必须与 x 一致
TEST_F(CompressorGradTilingTest, err_dx_hidden_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 3584}, {2, 8, 3584}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0UL);
}

// 输出维校验：d_wkv 的第 0 维必须等于 coff*headDim
TEST_F(CompressorGradTilingTest, err_dwkv_coff_d_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{512, 4096}, {512, 4096}}, ge::DT_BF16, ge::FORMAT_ND},   // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0UL);
}

// 输出维校验：d_wgate 的第 1 维必须等于 hiddenSize
TEST_F(CompressorGradTilingTest, err_dwgate_hidden_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 8192}, {1024, 8192}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0UL);
}

// 输出维校验：d_ape 的第 0 维必须等于 cmp_ratio
TEST_F(CompressorGradTilingTest, err_dape_cmp_ratio_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{8, 1024}, {8, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0UL);
}

// 输出维校验：d_ape 的第 1 维必须等于 coff*headDim
TEST_F(CompressorGradTilingTest, err_dape_coff_d_mismatch)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{4, 512}, {4, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},        // d_ape
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0UL);
}
// enable_ape=false：算子跳过 dApe 计算，dApeOut 仍是必选输出但内容无效，
// 因此 d_ape 允许传占位 shape（此处 [2,512]），tiling 不应因 d_ape shape 报错。
TEST_F(CompressorGradTilingTest, no_ape_skip_dape_shape_check)
{
    optiling::CompressorGradCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "CompressorGrad",
        {
            // Required inputs
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND},      // wgate
            {{{2, 2, 512}, {2, 2, 512}}, ge::DT_BF16, ge::FORMAT_ND},        // d_cmp_kv
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // softmax_score
            {{{2, 2, 8, 512}, {2, 2, 8, 512}}, ge::DT_FLOAT, ge::FORMAT_ND}, // kv
                                                                             // Optional inputs (empty for BSH)
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // cu_seqlens
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // seqused
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // start_pos
        },
        {
            {{{2, 8, 4096}, {2, 8, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_x
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wkv
            {{{1024, 4096}, {1024, 4096}}, ge::DT_BF16, ge::FORMAT_ND}, // d_wgate
            {{{2, 512}, {2, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},        // d_ape（占位，内容无效）
        },
        {
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"coff", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"enable_ape", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo, "Ascend950", CompressorGrad_tiling_A5SocInfo, 4096);
    int64_t expectTilingKey = 33;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}
