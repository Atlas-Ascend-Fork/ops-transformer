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
#include <vector>
#include <array>
#include <limits>
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"
#include "../../../op_host/moe_finalize_routing_v2_tiling.h"
#include "../../../op_kernel/arch35/moe_finalize_routing_v2_tiling_struct.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "common/include/op_host/op_const_def_transformer.h"

using namespace std;

namespace {
static const std::string kA5SocInfo = "{\n"
                                      "  \"hardware_info\": {\n"
                                      "    \"UB_SIZE\": 262144,\n"
                                      "    \"CORE_NUM\": 32,\n"
                                      "    \"socVersion\": \"Ascend910_95\"\n"
                                      "  }\n"
                                      "}";

std::vector<gert::TilingContextPara::OpAttr> DefaultExpertRangeAttrs(int64_t dropPadMode = 0, int64_t k = 1)
{
    return {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dropPadMode)},
        {"zero_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"copy_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(k)},
    };
}
} // namespace

class MoeFinalizeRoutingV2Arch35Tiling : public testing::Test {};

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_float_h_full)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(0, 1), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 30000, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_droppad_col_bf16)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{316, 96, 52}, {316, 96, 52}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{60088}, {60088}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{259, 52}, {259, 52}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{259, 52}, {259, 52}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{316, 52}, {316, 52}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{259, 232}, {259, 232}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{259, 232}, {259, 232}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{259, 52}, {259, 52}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(1, 232), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_bf16_split_h)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{248, 1, 6825}, {248, 1, 6825}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{157042}, {157042}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{674, 6825}, {674, 6825}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{674, 6825}, {674, 6825}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{248, 6825}, {248, 6825}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{674, 233}, {674, 233}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{674, 233}, {674, 233}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{674, 6825}, {674, 6825}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(3, 233), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_float16_h_full)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(0, 1), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_no_scales)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(0, 1), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_active_expert_range)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"zero_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{0, 2})},
        {"copy_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{2, 4})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{4, 6})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
    };
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", kA5SocInfo, 4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_constant_expert_inputs)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"zero_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{0, 2})},
        {"copy_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{2, 4})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{4, 6})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
    };
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", kA5SocInfo, 4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_invalid_expert_range_bounds)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"zero_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{20, 22})},
        {"copy_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
    };
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", kA5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_dropless_split_h_large_h)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8192}, {4, 8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(2, 1), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 20020, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_kh_full_load_small_k)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{64, 512}, {64, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{256}, {256}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{64, 512}, {64, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{64, 512}, {64, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{64, 512}, {64, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{64, 4}, {64, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{64, 4}, {64, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{64, 512}, {64, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(0, 4), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 40000, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_droppad_col_kh_full_load)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{4, 2, 16}, {4, 2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(1, 4), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 30010, "", expectWorkspaces);
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_droppad_invalid_expert_range)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"zero_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{0, 3})},
        {"copy_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{2, 4})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
    };
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{2, 4, 16}, {2, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 16}, {2, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", kA5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_invalid_expert_range_overlap)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"zero_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{0, 4})},
        {"copy_expert_range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{2, 6})},
        {"constant_expert_range",
         Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
        {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
    };
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", kA5SocInfo, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, MoeFinalizeRoutingV2_arch35_invalid_drop_pad_mode)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    gert::TilingContextPara tilingContextPara("MoeFinalizeRoutingV2",
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1}, {16, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DefaultExpertRangeAttrs(99, 1), &compileInfo, "Ascend950", kA5SocInfo,
                                              4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

namespace {
enum InputIndex : size_t {
    EXPANDED_X_IDX,
    EXPANDED_ROW_IDX_IDX,
    X1_IDX,
    X2_IDX,
    BIAS_IDX,
    SCALES_IDX,
    EXPERT_IDX,
    X_IDX,
    ALPHA1_IDX,
    ALPHA2_IDX,
    V_IDX,
    EXPANDED_X_SCALE_IDX,
    INPUT_COUNT
};
constexpr int64_t DROP_LESS_COL = 0;
constexpr int64_t DROP_LESS_ROW = 2;
constexpr int64_t DROP_PAD_ROW = 3;
constexpr int64_t BLOCK_SIZE = 64;
constexpr int64_t SCALE_PAIR_SIZE = 2;
constexpr int32_t kMx4AivCount = 40;
constexpr uint64_t kMx4UbSize = 256 * 1024;
constexpr uint64_t kMx4TilingDataCapacity = 4096;

template <typename Attr = gert::InfershapeContextPara::OpAttr>
std::vector<Attr> Mx4Attrs(int64_t mode, int64_t k)
{
    return {{"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(mode)},
            {"zero_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"copy_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"constant_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(k)}};
}

TEST(MoeFinalizeRoutingMx4, InfersOriginalTokenCountFromIndices)
{
    gert::InfershapeContextPara para("MoeFinalizeRoutingV2",
                                     {{{{5, 66}, {5, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
                                      {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{4, 66}, {4, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{5, 2, 2}, {5, 2, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
                                     {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}}, Mx4Attrs(2, 2));
    para.inputInstanceNum_.assign(INPUT_COUNT, 1);
    para.outputInstanceNum_ = {1};
    for (size_t i = X_IDX; i <= V_IDX; ++i) {
        para.inputInstanceNum_[i] = 0;
    }
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::vector<std::vector<int64_t>>{{3, 66}});
}

TEST(MoeFinalizeRoutingMx4, InfersPartialAndEmptyShapes)
{
    struct Case {
        gert::Shape expandedX;
        int64_t indexCount;
        gert::Shape scale;
        int64_t k;
        ge::graphStatus status;
        std::vector<int64_t> output;
    };
    for (const auto& entry :
         {Case{{5, -1}, 6, {5, 2, 2}, 2, ge::GRAPH_SUCCESS, {3, -1}},
          Case{{5, 66}, 0, {5, 2, 2}, 2, ge::GRAPH_SUCCESS, {0, 66}},
          Case{{-2}, 6, {-2}, 2, ge::GRAPH_SUCCESS, {3, -1}},
          Case{{5, 66}, -1, {5, 2, 2}, 2, ge::GRAPH_SUCCESS, {-1, 66}},
          Case{{5, -3}, 6, {5, 2, 2}, 2, ge::GRAPH_FAILED, {}}, Case{{5, 65}, 6, {5, 2, 2}, 2, ge::GRAPH_FAILED, {}},
          Case{{0, 66}, 6, {0, 2, 2}, 2, ge::GRAPH_FAILED, {}}, Case{{5, 66}, 5, {5, 2, 2}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 66}, 6, {6, 2, 2}, 2, ge::GRAPH_FAILED, {}}, Case{{5, 66}, 6, {5, 1, 2}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 66}, 6, {5, 2, 2}, 0, ge::GRAPH_FAILED, {}}}) {
        gert::StorageShape expandedX;
        expandedX.MutableOriginShape() = entry.expandedX;
        expandedX.MutableStorageShape() = entry.expandedX;
        gert::StorageShape scale;
        scale.MutableOriginShape() = entry.scale;
        scale.MutableStorageShape() = entry.scale;
        gert::InfershapeContextPara para("MoeFinalizeRoutingV2",
                                         {{expandedX, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
                                          {{{entry.indexCount}, {entry.indexCount}}, ge::DT_INT32, ge::FORMAT_ND},
                                          {scale, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
                                         {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}}, Mx4Attrs(DROP_LESS_ROW, entry.k));
        para.inputInstanceNum_.assign(INPUT_COUNT, 0);
        para.inputInstanceNum_[EXPANDED_X_IDX] = 1;
        para.inputInstanceNum_[EXPANDED_ROW_IDX_IDX] = 1;
        para.inputInstanceNum_[EXPANDED_X_SCALE_IDX] = 1;
        para.outputInstanceNum_ = {1};
        ExecuteTestCase(para, entry.status, {entry.output});
    }
}

TEST(MoeFinalizeRoutingHif4, UsesLegacyFp32Scales)
{
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    std::vector<TensorDescription> inputs(SCALES_IDX + 1, absent);
    inputs[EXPANDED_X_IDX] = {{{6, 64}, {6, 64}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    inputs[EXPANDED_ROW_IDX_IDX] = {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[SCALES_IDX] = {{{3, 2, 1}, {3, 2, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
    gert::TilingContextPara para("MoeFinalizeRoutingV2", inputs, {{{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
                                 DefaultExpertRangeAttrs(DROP_LESS_ROW), &compileInfo, "Ascend960DT", kMx4AivCount,
                                 kMx4UbSize, kMx4TilingDataCapacity);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_GE(info.tilingDataSize, sizeof(MoeFinalizeRoutingV2RegbaseTilingData));
    const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->k, 2);

    para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, absent);
    para.inputTensorDesc_.push_back({{{3, 2, 4}, {3, 2, 4}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
    TilingInfo withUnusedScale;
    ASSERT_TRUE(ExecuteTiling(para, withUnusedScale));
    EXPECT_EQ(withUnusedScale.tilingKey, info.tilingKey);
    ASSERT_EQ(withUnusedScale.tilingDataSize, info.tilingDataSize);
    EXPECT_EQ(std::memcmp(withUnusedScale.tilingData.get(), info.tilingData.get(), info.tilingDataSize), 0);
    para.inputTensorDesc_.pop_back();
    para.inputTensorDesc_[SCALES_IDX] = {{{3, 2, 1}, {3, 2, 1}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
    EXPECT_FALSE(ExecuteTiling(para, info));
}

} // namespace

TEST(MoeFinalizeRoutingMx4Tiling, SelectsStrategiesAndRoutingModes)
{
    constexpr uint64_t kBatchKey = 130000;
    constexpr uint64_t splitHKey = 140000;
    constexpr uint64_t fullKHKey = 150000;
    constexpr uint64_t fullRowKHKey = 160000;
    constexpr uint64_t dropPadKeyStep = 10;
    constexpr int64_t unalignedSplitWidth = 16450;
    constexpr int64_t tokenCount = 3;
    constexpr int64_t biasExpertCount = 4;
    struct Case {
        int64_t r, h, k;
        uint64_t key;
    };
    for (const auto& c : {Case{7, 66, 3, fullRowKHKey}, Case{1024, 512, 3, fullKHKey}, Case{5000, 512, 1000, kBatchKey},
                          Case{7, 65536, 3, splitHKey}, Case{7, unalignedSplitWidth, 3, splitHKey}}) {
        for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
            optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
            gert::TilingContextPara::TensorDescription xDesc =
                (mode == DROP_LESS_COL || mode == DROP_LESS_ROW) ?
                    gert::TilingContextPara::TensorDescription{
                        {{c.r, c.h}, {c.r, c.h}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND} :
                    gert::TilingContextPara::TensorDescription{
                        {{c.r, 1, c.h}, {c.r, 1, c.h}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND};
            gert::TilingContextPara para(
                "MoeFinalizeRoutingV2",
                {xDesc,
                 {{{tokenCount * c.k}, {tokenCount * c.k}}, ge::DT_INT32, ge::FORMAT_ND},
                 {{{tokenCount, c.h}, {tokenCount, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                 {{{tokenCount, c.h}, {tokenCount, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                 {{{biasExpertCount, c.h}, {biasExpertCount, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                 {{{tokenCount, c.k}, {tokenCount, c.k}}, ge::DT_FLOAT, ge::FORMAT_ND},
                 {{{tokenCount, c.k}, {tokenCount, c.k}}, ge::DT_INT32, ge::FORMAT_ND}},
                {{{{tokenCount, c.h}, {tokenCount, c.h}}, ge::DT_BF16, ge::FORMAT_ND}},
                Mx4Attrs<gert::TilingContextPara::OpAttr>(mode, c.k), &compileInfo, "Ascend950", kMx4AivCount,
                kMx4UbSize, kMx4TilingDataCapacity, kA5SocInfo);
            para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND});
            const int64_t scaleBlocks = (c.h + BLOCK_SIZE - 1) / BLOCK_SIZE;
            para.inputTensorDesc_.push_back({{{c.r, scaleBlocks, SCALE_PAIR_SIZE}, {c.r, scaleBlocks, SCALE_PAIR_SIZE}},
                                             ge::DT_FLOAT8_E8M0,
                                             ge::FORMAT_ND});
            if (c.h == unalignedSplitWidth) {
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(para, info));
                ASSERT_EQ(info.tilingKey, c.key + mode * dropPadKeyStep);
                ASSERT_GE(info.tilingDataSize, sizeof(MoeFinalizeRoutingV2RegbaseTilingData));
                const auto* data =
                    reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
                EXPECT_LT(data->hFactor, c.h);
                ASSERT_GT(data->hFactor, 0);
                EXPECT_EQ(data->hFactor % BLOCK_SIZE, 0);
                EXPECT_EQ(data->hLoop, (c.h + data->hFactor - 1) / data->hFactor);
                EXPECT_EQ((data->hLoop - 1) * data->hFactor + data->tailHFactor, c.h);
                EXPECT_GT(info.blockNum, static_cast<size_t>(tokenCount));
                EXPECT_EQ(info.blockNum, std::min<size_t>(kMx4AivCount, tokenCount * data->hLoop));
            } else {
                ExecuteTestCase(para, ge::GRAPH_SUCCESS, c.key + mode * dropPadKeyStep, "", std::vector<size_t>{0});
            }
        }
    }
}

TEST(MoeFinalizeRoutingMx4Tiling, RejectsInvalidInputsThroughCommonValidation)
{
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    struct Case {
        size_t index;
        TensorDescription tensor;
    };
    const std::vector<Case> cases = {
        {EXPANDED_X_IDX, {{{5, 65}, {5, 65}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND}},
        {EXPANDED_X_IDX, {{{0, 66}, {0, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND}},
        {EXPANDED_ROW_IDX_IDX, {{{5}, {5}}, ge::DT_INT32, ge::FORMAT_ND}},
        {EXPANDED_ROW_IDX_IDX, {{{6}, {6}}, ge::DT_INT64, ge::FORMAT_ND}},
        {X1_IDX, {{{4, 66}, {4, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
        {X1_IDX, {{{3, 66}, {3, 66}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {X1_IDX, {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}},
        {BIAS_IDX, {{{4, 64}, {4, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{5, 1, 2}, {5, 1, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{5, 2, 2}, {5, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
        {EXPERT_IDX, {{{3, 3}, {3, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
        {EXPERT_IDX, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
        {X_IDX, {{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
        {ALPHA1_IDX, {{{1, 66}, {1, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
        {ALPHA2_IDX, {{{1, 66}, {1, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
        {V_IDX, {{{1, 66}, {1, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.index);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
        gert::TilingContextPara para("MoeFinalizeRoutingV2",
                                     {{{{5, 66}, {5, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
                                      {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{4, 66}, {4, 66}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND}},
                                     {{{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND}},
                                     Mx4Attrs<gert::TilingContextPara::OpAttr>(DROP_LESS_ROW, 2), &compileInfo,
                                     "Ascend950", kMx4AivCount, kMx4UbSize, kMx4TilingDataCapacity, kA5SocInfo);
        para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND});
        para.inputTensorDesc_.push_back({{{5, 2, 2}, {5, 2, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
        if (c.index < para.inputTensorDesc_.size()) {
            para.inputTensorDesc_[c.index] = c.tensor;
        } else {
            para.outputTensorDesc_[0] = c.tensor;
        }
        ExecuteTestCase(para, ge::GRAPH_FAILED, 0, "", {});
    }
}

TEST(MoeFinalizeRoutingMx4Tiling, RejectsSpecialExpertRanges)
{
    using Attr = gert::TilingContextPara::OpAttr;
    const gert::TilingContextPara::TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    std::vector<gert::TilingContextPara::TensorDescription> inputs(INPUT_COUNT, absent);
    inputs[EXPANDED_X_IDX] = {{{5, 66}, {5, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND};
    inputs[EXPANDED_ROW_IDX_IDX] = {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[EXPANDED_X_SCALE_IDX] = {{{5, 2, 2}, {5, 2, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
    const char* rangeNames[] = {"zero_expert_range", "copy_expert_range", "constant_expert_range"};
    for (size_t i = 0; i < std::size(rangeNames); ++i) {
        for (const auto& range : {std::vector<int64_t>{0, 1}, std::vector<int64_t>{0}}) {
            auto attrs = Mx4Attrs<Attr>(DROP_LESS_ROW, 2);
            attrs[i + 1] = {rangeNames[i],
                            Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>(range))};
            optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
            gert::TilingContextPara para("MoeFinalizeRoutingV2", inputs,
                                         {{{{3, 66}, {3, 66}}, ge::DT_BF16, ge::FORMAT_ND}}, attrs, &compileInfo,
                                         "Ascend950", kMx4AivCount, kMx4UbSize, kMx4TilingDataCapacity, kA5SocInfo);
            ExecuteTestCase(para, ge::GRAPH_FAILED, 0, "", {});
        }
    }
}

namespace {
constexpr int64_t MX8_SCALE_BLOCK_SIZE = 32;
constexpr int64_t MX8_SCALE_ALIGN = 2;
constexpr int32_t kMx8AivCount = 40;
constexpr uint64_t kMx8UbSize = 256 * 1024;
constexpr uint64_t kMx8TilingDataCapacity = 4096;

int64_t Mx8ScaleStride(int64_t h)
{
    return ((h + MX8_SCALE_BLOCK_SIZE - 1) / MX8_SCALE_BLOCK_SIZE + MX8_SCALE_ALIGN - 1) / MX8_SCALE_ALIGN *
           MX8_SCALE_ALIGN;
}

TEST(MoeFinalizeRoutingMx8, InfersTokenCountFromIndices)
{
    gert::InfershapeContextPara para("MoeFinalizeRoutingV2",
                                     {{{{6, 64}, {6, 64}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                      {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{4, 64}, {4, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{6, 2}, {6, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
                                     {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}}, Mx4Attrs(2, 2));
    para.inputInstanceNum_.assign(INPUT_COUNT, 1);
    para.outputInstanceNum_ = {1};
    for (size_t i = X_IDX; i <= V_IDX; ++i) {
        para.inputInstanceNum_[i] = 0;
    }
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::vector<std::vector<int64_t>>{{3, 64}});
}

TEST(MoeFinalizeRoutingMx8, InfersPartialAndEmptyShapes)
{
    struct Case {
        gert::Shape expandedX;
        int64_t indexCount;
        gert::Shape scale;
        int64_t k;
        ge::graphStatus status;
        std::vector<int64_t> output;
    };
    const int64_t stride = Mx8ScaleStride(64);
    // scale shares physical rows with expanded_x (R = dim0 for 2D), not NUM_ROWS*K:
    // R < indexCount is valid, wrong row count / stride / k are rejected.
    for (const auto& entry :
         {Case{{5, -1}, 6, {5, stride}, 2, ge::GRAPH_SUCCESS, {3, -1}},
          Case{{5, 64}, 0, {5, stride}, 2, ge::GRAPH_SUCCESS, {0, 64}},
          Case{{-2}, 6, {-2}, 2, ge::GRAPH_SUCCESS, {3, -1}},
          Case{{5, 64}, -1, {5, stride}, 2, ge::GRAPH_SUCCESS, {-1, 64}},
          Case{{5, -3}, 6, {5, stride}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 65}, 6, {5, stride}, 2, ge::GRAPH_FAILED, {}}, Case{{5, 32}, 6, {5, 1}, 2, ge::GRAPH_FAILED, {}},
          // H=33 非 32 倍数：补齐范式（参考 IsHFullLoad）下合法，scale 宽度按公式为 2。
          Case{{5, 33}, 6, {5, 2}, 2, ge::GRAPH_SUCCESS, {3, 33}},
          // H=65 非 32 倍数且 scale 宽度正确（4）：完整合法。
          Case{{5, 65}, 6, {5, 4}, 2, ge::GRAPH_SUCCESS, {3, 65}},
          Case{{5, 64}, 5, {5, stride}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 64}, 6, {6, stride}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 64}, 6, {5, stride + 2}, 2, ge::GRAPH_FAILED, {}},
          Case{{5, 64}, 6, {5, stride}, 0, ge::GRAPH_FAILED, {}}}) {
        gert::StorageShape expandedX;
        expandedX.MutableOriginShape() = entry.expandedX;
        expandedX.MutableStorageShape() = entry.expandedX;
        gert::StorageShape scale;
        scale.MutableOriginShape() = entry.scale;
        scale.MutableStorageShape() = entry.scale;
        gert::InfershapeContextPara para("MoeFinalizeRoutingV2",
                                         {{expandedX, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                          {{{entry.indexCount}, {entry.indexCount}}, ge::DT_INT32, ge::FORMAT_ND},
                                          {scale, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
                                         {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}}, Mx4Attrs(DROP_LESS_ROW, entry.k));
        para.inputInstanceNum_.assign(INPUT_COUNT, 0);
        para.inputInstanceNum_[EXPANDED_X_IDX] = 1;
        para.inputInstanceNum_[EXPANDED_ROW_IDX_IDX] = 1;
        para.inputInstanceNum_[EXPANDED_X_SCALE_IDX] = 1;
        para.outputInstanceNum_ = {1};
        ExecuteTestCase(para, entry.status, {entry.output});
    }
}
} // namespace

TEST(MoeFinalizeRoutingMx8Tiling, SelectsStrategiesAndRoutingModes)
{
    constexpr uint64_t hFullLoadKey = 90000;
    constexpr uint64_t splitHKey = 100000;
    constexpr uint64_t fullKHKey = 110000;
    constexpr uint64_t fullRowKHKey = 120000;
    constexpr uint64_t dropPadKeyStep = 10;
    constexpr int64_t alignedSplitWidth = 16448;
    constexpr int64_t fp32Lanes = 256 / sizeof(float); // Ascend950 vector register
    // With 40 AIVs and 5 rows the old tiler assigned 125 scale groups (4000 columns).
    constexpr int64_t oddGroupWidth = 32000;
    struct Case {
        int64_t r, h, k, tokens;
        uint64_t key;
    };
    // tokens=128 makes the dropless whole-tensor residency probe exceed the UB
    // budget so the K-H strategy (not Row-K-H) is selected.
    // h=33 is not a multiple of 32: the whole-tensor Row-K-H strategy is gated by its
    // alignment requirement and the K-H strategy (aligned per-route slots) is selected.
    for (const auto& c :
         {Case{7, 64, 3, 3, fullRowKHKey}, Case{7, 33, 3, 3, fullKHKey}, Case{1024, 512, 4, 128, fullKHKey},
          Case{5000, 2048, 64, 3, hFullLoadKey}, Case{16, 810784, 8, 1, splitHKey}, Case{7, 65536, 3, 3, splitHKey},
          Case{7, alignedSplitWidth, 3, 3, splitHKey}, Case{15, oddGroupWidth, 3, 5, splitHKey},
          Case{7, 131073, 3, 39, splitHKey}}) {
        for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
            SCOPED_TRACE(testing::Message()
                         << "r=" << c.r << " h=" << c.h << " k=" << c.k << " tokens=" << c.tokens << " mode=" << mode);
            const bool isDropLess = (mode == DROP_LESS_COL || mode == DROP_LESS_ROW);
            // In drop/pad mode the bias row count must match the expert count E;
            // in dropless mode the bias must also hold at least K experts.
            const int64_t biasRows = isDropLess ? std::max<int64_t>(4, c.k) : c.r;
            optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx8AivCount, kMx8UbSize};
            gert::TilingContextPara::TensorDescription xDesc =
                isDropLess ?
                    gert::TilingContextPara::TensorDescription{
                        {{c.r, c.h}, {c.r, c.h}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND} :
                    gert::TilingContextPara::TensorDescription{
                        {{c.r, 1, c.h}, {c.r, 1, c.h}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
            gert::TilingContextPara para("MoeFinalizeRoutingV2",
                                         {xDesc,
                                          {{{c.tokens * c.k}, {c.tokens * c.k}}, ge::DT_INT32, ge::FORMAT_ND},
                                          {{{c.tokens, c.h}, {c.tokens, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                                          {{{c.tokens, c.h}, {c.tokens, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                                          {{{biasRows, c.h}, {biasRows, c.h}}, ge::DT_BF16, ge::FORMAT_ND},
                                          {{{c.tokens, c.k}, {c.tokens, c.k}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{c.tokens, c.k}, {c.tokens, c.k}}, ge::DT_INT32, ge::FORMAT_ND}},
                                         {{{{c.tokens, c.h}, {c.tokens, c.h}}, ge::DT_BF16, ge::FORMAT_ND}},
                                         Mx4Attrs<gert::TilingContextPara::OpAttr>(mode, c.k), &compileInfo,
                                         "Ascend950", kMx8AivCount, kMx8UbSize, kMx8TilingDataCapacity, kA5SocInfo);
            para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND});
            const int64_t stride = Mx8ScaleStride(c.h);
            // scale rows follow expanded_x physical rows: 2D dropless R=r, 3D drop/pad R=E*C=r*1
            para.inputTensorDesc_.push_back({{{c.r, stride}, {c.r, stride}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
            if (c.key == splitHKey) {
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(para, info));
                ASSERT_EQ(info.tilingKey, c.key + mode * dropPadKeyStep);
                ASSERT_GE(info.tilingDataSize, sizeof(MoeFinalizeRoutingV2RegbaseTilingData));
                const auto* data =
                    reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
                EXPECT_LT(data->hFactor, c.h);
                ASSERT_GT(data->hFactor, 0);
                EXPECT_EQ(data->hFactor % MX8_SCALE_BLOCK_SIZE, 0);
                EXPECT_EQ(data->hFactor % fp32Lanes, 0);
                EXPECT_LE(data->tailHFactor, data->hFactor);
                // FP8, FP32 accumulator, three BF16 inputs, aligned scales and one weight slot.
                const int64_t scaleBytes = (data->hFactor / MX8_SCALE_BLOCK_SIZE + 31) / 32 * 32;
                constexpr int64_t bytesPerColumn = sizeof(uint8_t) + sizeof(float) + 3 * sizeof(uint16_t);
                EXPECT_LE(data->hFactor * bytesPerColumn + scaleBytes + 32, static_cast<int64_t>(kMx8UbSize));
                EXPECT_EQ(data->hLoop, (c.h + data->hFactor - 1) / data->hFactor);
                EXPECT_GT(data->tailHFactor, 0);
                EXPECT_EQ((data->hLoop - 1) * data->hFactor + data->tailHFactor, c.h);
                EXPECT_GT(info.blockNum, static_cast<size_t>(c.tokens));
                EXPECT_EQ(info.blockNum, std::min<size_t>(kMx8AivCount, c.tokens * data->hLoop));
            } else {
                ExecuteTestCase(para, ge::GRAPH_SUCCESS, c.key + mode * dropPadKeyStep, "", std::vector<size_t>{0});
            }
        }
    }
}

TEST(MoeFinalizeRoutingMx8Tiling, DroppadCoversAllExpertCapacityRows)
{
    // Drop/pad expanded_x is (E, C, H) with E*C gatherable rows; every
    // strategy must expose activeNum = E*C, not only E.
    constexpr int64_t e = 4;
    constexpr int64_t c = 4;
    constexpr int64_t h = 160;
    constexpr int64_t k = 2;
    constexpr int64_t tokens = 8;
    // Reuse the strategy constants declared by SelectsStrategiesAndRoutingModes
    // and derive the scale width instead of hard-coding it per H.
    constexpr uint64_t fullRowKHKey = 120000;
    constexpr uint64_t dropPadKeyStep = 10;
    const int64_t scaleWidth = Mx8ScaleStride(h);
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx8AivCount, kMx8UbSize};
    for (const int64_t mode : {DROP_PAD_ROW, DROP_LESS_COL + 1}) {
        gert::TilingContextPara para("MoeFinalizeRoutingV2",
                                     {{{{e, c, h}, {e, c, h}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                      {{{tokens * k}, {tokens * k}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{e, h}, {e, h}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{tokens, k}, {tokens, k}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{tokens, k}, {tokens, k}}, ge::DT_INT32, ge::FORMAT_ND}},
                                     {{{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND}},
                                     Mx4Attrs<gert::TilingContextPara::OpAttr>(mode, k), &compileInfo, "Ascend950",
                                     kMx8AivCount, kMx8UbSize, kMx8TilingDataCapacity, kA5SocInfo);
        para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND});
        para.inputTensorDesc_.push_back(
            {{{e * c, scaleWidth}, {e * c, scaleWidth}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        ASSERT_EQ(info.tilingKey, fullRowKHKey + mode * dropPadKeyStep);
        ASSERT_GE(info.tilingDataSize, sizeof(MoeFinalizeRoutingV2RegbaseTilingData));
        const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->activeNum, e * c);
    }
}

TEST(MoeFinalizeRoutingMx8Tiling, RejectsInvalidInputsThroughCommonValidation)
{
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    struct Case {
        size_t index;
        TensorDescription tensor;
    };
    const std::vector<Case> cases = {
        {EXPANDED_X_IDX, {{{5, 65}, {5, 65}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}},
        {EXPANDED_X_IDX, {{{0, 64}, {0, 64}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}},
        {EXPANDED_ROW_IDX_IDX, {{{5}, {5}}, ge::DT_INT32, ge::FORMAT_ND}},
        {EXPANDED_ROW_IDX_IDX, {{{6}, {6}}, ge::DT_INT64, ge::FORMAT_ND}},
        {X1_IDX, {{{4, 64}, {4, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {X1_IDX, {{{3, 64}, {3, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {X1_IDX, {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}},
        {BIAS_IDX, {{{4, 32}, {4, 32}}, ge::DT_BF16, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{7, 2}, {7, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{6, 2}, {6, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}},
        {EXPERT_IDX, {{{3, 3}, {3, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
        {EXPERT_IDX, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
        {X_IDX, {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {ALPHA1_IDX, {{{1, 64}, {1, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {ALPHA2_IDX, {{{1, 64}, {1, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {V_IDX, {{{1, 64}, {1, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.index);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx8AivCount, kMx8UbSize};
        gert::TilingContextPara para("MoeFinalizeRoutingV2",
                                     {{{{5, 64}, {5, 64}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                      {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{4, 64}, {4, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND}},
                                     {{{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
                                     Mx4Attrs<gert::TilingContextPara::OpAttr>(DROP_LESS_ROW, 2), &compileInfo,
                                     "Ascend950", kMx8AivCount, kMx8UbSize, kMx8TilingDataCapacity, kA5SocInfo);
        para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND});
        para.inputTensorDesc_.push_back({{{5, 2}, {5, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
        if (c.index < para.inputTensorDesc_.size()) {
            para.inputTensorDesc_[c.index] = c.tensor;
        } else {
            para.outputTensorDesc_[0] = c.tensor;
        }
        ExecuteTestCase(para, ge::GRAPH_FAILED, 0, "", {});
    }
}

TEST(MoeFinalizeRoutingMx8Tiling, RejectsSpecialExpertRanges)
{
    using Attr = gert::TilingContextPara::OpAttr;
    const gert::TilingContextPara::TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    std::vector<gert::TilingContextPara::TensorDescription> inputs(INPUT_COUNT, absent);
    inputs[EXPANDED_X_IDX] = {{{5, 64}, {5, 64}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND};
    inputs[EXPANDED_ROW_IDX_IDX] = {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[EXPANDED_X_SCALE_IDX] = {{{5, 2}, {5, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
    const char* rangeNames[] = {"zero_expert_range", "copy_expert_range", "constant_expert_range"};
    for (size_t i = 0; i < std::size(rangeNames); ++i) {
        for (const auto& range : {std::vector<int64_t>{0, 1}, std::vector<int64_t>{0}}) {
            auto attrs = Mx4Attrs<Attr>(DROP_LESS_ROW, 2);
            attrs[i + 1] = {rangeNames[i],
                            Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>(range))};
            optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx8AivCount, kMx8UbSize};
            gert::TilingContextPara para("MoeFinalizeRoutingV2", inputs,
                                         {{{{3, 64}, {3, 64}}, ge::DT_BF16, ge::FORMAT_ND}}, attrs, &compileInfo,
                                         "Ascend950", kMx8AivCount, kMx8UbSize, kMx8TilingDataCapacity, kA5SocInfo);
            ExecuteTestCase(para, ge::GRAPH_FAILED, 0, "", {});
        }
    }
}

TEST_F(MoeFinalizeRoutingV2Arch35Tiling, WithoutScalesRequiresPositiveK)
{
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {40, 262144};
    for (const int64_t k : {0, -1, 2}) {
        SCOPED_TRACE(k);
        gert::TilingContextPara tilingContextPara(
            "MoeFinalizeRoutingV2",
            {{{{6, 16}, {6, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND}},
            {{{{3, 16}, {3, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}}, DefaultExpertRangeAttrs(2, k), &compileInfo,
            "Ascend950", kA5SocInfo, 4096);
        TilingInfo tilingInfo{};
        EXPECT_EQ(ExecuteTiling(tilingContextPara, tilingInfo), k > 0);
    }
}
