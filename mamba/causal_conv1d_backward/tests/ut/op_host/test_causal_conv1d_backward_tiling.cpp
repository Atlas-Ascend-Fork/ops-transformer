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
 * \file test_causal_conv1d_backward_tiling.cpp
 * \brief Unit tests for CausalConv1dBackward tiling logic.
 */

#include <gtest/gtest.h>
#include <iostream>

#include "../../../op_host/arch35/causal_conv1d_backward_tiling.cpp"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// ============================================================
// Common helpers
// ============================================================

static std::vector<gert::TilingContextPara::OpAttr> MakeAttrs(std::string activationMode = "silu")
{
    return {
        {"activation_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(activationMode)},
    };
}

class CausalConv1dBackwardTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "CausalConv1dBackwardTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "CausalConv1dBackwardTiling TearDown" << std::endl;
    }
};

// ============================================================
// 3D 固定 batch
// ============================================================

TEST_F(CausalConv1dBackwardTiling, bwd_3d_fp16_b2_s32_d1024_w4)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // grad_y
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // x
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},         // weight
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},                         // query_start_loc
                              },
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // grad_x
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},         // grad_weight
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_SUCCESS, UINT64_MAX);
}

TEST_F(CausalConv1dBackwardTiling, bwd_3d_bf16_b1_s64_d512_w2_act_none)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("none");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{1, 64, 512}, {1, 64, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{1, 64, 512}, {1, 64, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{2, 512}, {2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{1, 64, 512}, {1, 64, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                  {{{2, 512}, {2, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// ============================================================
// 2D varlen（query_start_loc 必须提供）
// ============================================================

TEST_F(CausalConv1dBackwardTiling, bwd_2d_varlen_fp16_d8192_w4)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // grad_y
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // x
                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},     // weight
                                  {{{5}, {5}}, ge::DT_INT32, ge::FORMAT_ND},                   // query_start_loc
                              },
                              {
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_SUCCESS, UINT64_MAX);
}

// ============================================================
// 异常路径
// ============================================================

TEST_F(CausalConv1dBackwardTiling, reject_2d_without_qsl)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}, // query_start_loc 未提供
                              },
                              {
                                  {{{128, 8192}, {128, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}

TEST_F(CausalConv1dBackwardTiling, reject_kernel_width_5)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{5, 1024}, {5, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{5, 1024}, {5, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}

TEST_F(CausalConv1dBackwardTiling, reject_int32_dtype)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}

TEST_F(CausalConv1dBackwardTiling, reject_invalid_activation)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("gelu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}

TEST_F(CausalConv1dBackwardTiling, reject_dim_not_32b_aligned)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 511}, {2, 32, 511}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{2, 32, 511}, {2, 32, 511}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 511}, {4, 511}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{2, 32, 511}, {2, 32, 511}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 511}, {4, 511}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}

TEST_F(CausalConv1dBackwardTiling, reject_weight_dim_mismatch)
{
    optiling::CausalConv1dBackwardCompileInfo c{};
    auto a = MakeAttrs("silu");
    gert::TilingContextPara p("CausalConv1dBackward",
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 512}, {4, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                              },
                              {
                                  {{{2, 32, 1024}, {2, 32, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                              },
                              a, &c, "Ascend950PR_9599", 64, 253952);
    ExecuteTestCase(p, ge::GRAPH_FAILED);
}
