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
#include <functional>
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
// UB bytes of the route meta buffers that the HIFLOAT4 kernels allocate: one int32 array for the row indexes, plus
// an int32 array for the expert indexes when bias is provided and a uint16 array for the routing weights when they
// are provided. Each array holds HIF4_ROUTE_META_CAP_ELEMS elements.
int64_t MetaBytes(bool withBias, bool withWeights)
{
    int64_t bytes = HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(int32_t));
    if (withBias) {
        bytes += HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(int32_t));
    }
    if (withWeights) {
        bytes += HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(uint16_t));
    }
    return bytes;
}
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

// hif4: the dequantization scale is passed in expanded_x_scale, aligned with expanded_x by physical row, of
// shape (R, H/64). K is given by the attribute k, and scales holds the optional BF16 routing weights. The SoC
// information is used by the platform check, and the UB size is given by compileInfo.
gert::TilingContextPara BuildHif4Para(int64_t mode, int64_t r, int64_t h, int64_t k, int64_t tokens, bool withWeights,
                                      optiling::MoeFinalizeRoutingCompileInfoV2& compileInfo,
                                      const std::vector<gert::TilingContextPara::OpAttr>& attrs = {})
{
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    const bool isDropLess = (mode == DROP_LESS_COL || mode == DROP_LESS_ROW);
    // In drop/pad mode the row count of bias must equal the expert count E; in dropless mode bias must hold
    // at least K experts
    const int64_t biasRows = isDropLess ? std::max<int64_t>(4, k) : r;
    const TensorDescription xDesc =
        isDropLess ? TensorDescription{{{r, h}, {r, h}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND} :
                     TensorDescription{{{r, 1, h}, {r, 1, h}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    gert::TilingContextPara para(
        "MoeFinalizeRoutingV2",
        {xDesc,
         {{{tokens * k}, {tokens * k}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{biasRows, h}, {biasRows, h}}, ge::DT_BF16, ge::FORMAT_ND},
         withWeights ? TensorDescription{{{tokens, k}, {tokens, k}}, ge::DT_BF16, ge::FORMAT_ND} : absent,
         {{{tokens, k}, {tokens, k}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND}},
        attrs.empty() ? Mx4Attrs<gert::TilingContextPara::OpAttr>(mode, k) : attrs, &compileInfo, "Ascend960DT",
        kMx4AivCount, kMx4UbSize, kMx4TilingDataCapacity, kA5SocInfo);
    para.inputTensorDesc_.resize(EXPANDED_X_SCALE_IDX, absent);
    // The scale is aligned with expanded_x by physical row: R = dim0 for a 2D dropless input and R = E*C for
    // a 3D drop/pad input (C = 1 here)
    para.inputTensorDesc_.push_back({{{r, h / BLOCK_SIZE}, {r, h / BLOCK_SIZE}}, ge::DT_FLOAT, ge::FORMAT_ND});
    return para;
}

TEST(MoeFinalizeRoutingHif4Tiling, SelectsStrategiesWithRowAlignedScale)
{
    constexpr uint64_t khFullLoadKey = 50000;
    constexpr uint64_t hFullLoadKey = 60000;
    constexpr uint64_t splitHKey = 70000;
    constexpr uint64_t rowKHFullLoadKey = 80000;
    constexpr uint64_t dropPadKeyStep = 10;
    struct Case {
        int64_t r;
        int64_t h;
        int64_t k;
        int64_t tokens;
        uint64_t key;
    };
    // Each HIFLOAT4 element takes 4 bits: expandedX is R*H/2 bytes and the scale is R*H/16 bytes. A small R
    // keeps the whole tensor resident (RowKH); a large R with a small K loads K rows at a time (KH); a large K
    // loads whole H rows (HFull); a large H splits H (SplitH).
    for (const auto& c : {Case{7, 64, 3, 3, rowKHFullLoadKey}, Case{200000, 64, 3, 3, khFullLoadKey},
                          Case{3000, 2048, 1000, 3, hFullLoadKey}, Case{7, 65536, 3, 3, splitHKey}}) {
        for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
            for (const bool withWeights : {false, true}) {
                SCOPED_TRACE(testing::Message() << "r=" << c.r << " h=" << c.h << " k=" << c.k << " tokens=" << c.tokens
                                                << " mode=" << mode << " weights=" << withWeights);
                optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
                TilingInfo info;
                ASSERT_TRUE(
                    ExecuteTiling(BuildHif4Para(mode, c.r, c.h, c.k, c.tokens, withWeights, compileInfo), info));
                EXPECT_EQ(info.tilingKey, c.key + mode * dropPadKeyStep);
                ASSERT_GE(info.tilingDataSize, sizeof(MoeFinalizeRoutingV2RegbaseTilingData));
                const auto* data =
                    reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
                EXPECT_EQ(data->k, c.k);
                EXPECT_EQ(data->row, c.tokens);
                // activeNum is the number of physical rows that can be gathered and equals the row count of
                // the scale
                EXPECT_EQ(data->activeNum, c.r);
                // With routing weights the weight buffer is a fixed K slots (K*2 bytes), so the budget must not
                // grow with K squared; with K*K*2 bytes, kFactor would be squeezed down to 1
                if (withWeights && c.key == hFullLoadKey) {
                    EXPECT_GT(data->kFactor, 1);
                }
            }
        }
    }
}

TEST(MoeFinalizeRoutingHif4Tiling, RejectsInvalidInputs)
{
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    using OpAttr = gert::TilingContextPara::OpAttr;
    constexpr int64_t r = 8;
    constexpr int64_t h = 128;
    constexpr int64_t k = 2;
    constexpr int64_t tokens = 4;
    constexpr int64_t scaleWidth = h / BLOCK_SIZE;
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
    TilingInfo baseline;
    ASSERT_TRUE(ExecuteTiling(BuildHif4Para(DROP_LESS_ROW, r, h, k, tokens, false, compileInfo), baseline));

    using Mutate = std::function<void(std::vector<TensorDescription>&, std::vector<OpAttr>&)>;
    auto expectRejected = [&](const char* name, const Mutate& mutate) {
        SCOPED_TRACE(name);
        auto para = BuildHif4Para(DROP_LESS_ROW, r, h, k, tokens, false, compileInfo);
        mutate(para.inputTensorDesc_, para.attrs_);
        TilingInfo rejected;
        EXPECT_FALSE(ExecuteTiling(para, rejected));
    };
    const auto rowDesc = [](int64_t rows, int64_t cols, ge::DataType dtype) {
        return TensorDescription{{{rows, cols}, {rows, cols}}, dtype, ge::FORMAT_ND};
    };

    // Dequantization scale
    expectRejected("expanded_x_scale is required", [&](auto& in, auto&) { in[EXPANDED_X_SCALE_IDX] = absent; });
    expectRejected("expanded_x_scale must be FLOAT",
                   [&](auto& in, auto&) { in[EXPANDED_X_SCALE_IDX] = rowDesc(r, scaleWidth, ge::DT_FLOAT8_E8M0); });
    expectRejected("scale rows must follow the physical rows of expanded_x",
                   [&](auto& in, auto&) { in[EXPANDED_X_SCALE_IDX] = rowDesc(r + 1, scaleWidth, ge::DT_FLOAT); });
    expectRejected("scale width must be H/64",
                   [&](auto& in, auto&) { in[EXPANDED_X_SCALE_IDX] = rowDesc(r, scaleWidth * 2, ge::DT_FLOAT); });
    expectRejected("legacy logical scale layout is no longer accepted", [&](auto& in, auto&) {
        in[EXPANDED_X_SCALE_IDX] = absent;
        in[SCALES_IDX] =
            TensorDescription{{{tokens, k, scaleWidth}, {tokens, k, scaleWidth}}, ge::DT_FLOAT, ge::FORMAT_ND};
    });
    // Routing weights
    expectRejected("routing weights must be BF16",
                   [&](auto& in, auto&) { in[SCALES_IDX] = rowDesc(tokens, k, ge::DT_FLOAT); });
    expectRejected("routing weights must be (NUM_ROWS, K)",
                   [&](auto& in, auto&) { in[SCALES_IDX] = rowDesc(tokens, k + 1, ge::DT_BF16); });
    // Auxiliary inputs and the index
    expectRejected("x1 must be BF16", [&](auto& in, auto&) { in[X1_IDX] = rowDesc(tokens, h, ge::DT_FLOAT16); });
    expectRejected("index count must be divisible by k", [&](auto& in, auto&) {
        in[EXPANDED_ROW_IDX_IDX] =
            TensorDescription{{{tokens * k + 1}, {tokens * k + 1}}, ge::DT_INT32, ge::FORMAT_ND}; // 1D, length 9
    });
    // K is given by the attribute k
    expectRejected("k must be positive", [&](auto&, auto& attrs) { attrs = Mx4Attrs<OpAttr>(DROP_LESS_ROW, 0); });
    expectRejected("k must match the index count",
                   [&](auto&, auto& attrs) { attrs = Mx4Attrs<OpAttr>(DROP_LESS_ROW, k + 1); });
    // K is resolved as for non-quantized inputs: dim 1 of scales when scales is provided (the attribute k, 1
    // by default or 0, is not used), and the attribute k when scales is absent.
    for (const int64_t attrK : {0, 1}) {
        SCOPED_TRACE(testing::Message() << "attr k=" << attrK);
        TilingInfo derived;
        ASSERT_TRUE(ExecuteTiling(
            BuildHif4Para(DROP_LESS_ROW, r, h, k, tokens, true, compileInfo, Mx4Attrs<OpAttr>(DROP_LESS_ROW, attrK)),
            derived));
        const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(derived.tilingData.get());
        EXPECT_EQ(data->k, k);
    }
    expectRejected("k must match scales dim1", [&](auto& in, auto& attrs) {
        in[SCALES_IDX] = rowDesc(tokens, k, ge::DT_BF16);
        attrs = Mx4Attrs<OpAttr>(DROP_LESS_ROW, k + 1);
    });
    // Zero / copy / constant experts are not supported, as for MXFP4 and MXFP8
    expectRejected("special expert inputs are not supported",
                   [&](auto& in, auto&) { in[X_IDX] = rowDesc(tokens, h, ge::DT_BF16); });
    expectRejected("special expert ranges are not supported", [&](auto&, auto& attrs) {
        attrs = Mx4Attrs<OpAttr>(DROP_LESS_ROW, k);
        attrs[1].attr_ = Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{0, 1});
    });
    // H must be a multiple of 64
    TilingInfo badWidth;
    EXPECT_FALSE(ExecuteTiling(BuildHif4Para(DROP_LESS_ROW, r, h + 32, k, tokens, false, compileInfo), badWidth));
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
        int64_t r;
        int64_t h;
        int64_t k;
        int64_t tokens;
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

// K is resolved by the same rule for quantized and non-quantized inputs: when the routing weights scales
// (optional input SCALES_IDX) are provided, K is dim 1 of scales and the attribute k may keep its default 1 (an
// explicit k greater than 1 must equal dim 1 of scales); when scales is absent, K is the attribute k.
TEST(MoeFinalizeRoutingMx8Tiling, ResolvesKLikeNonQuantizedInput)
{
    using Attr = gert::TilingContextPara::OpAttr;
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    constexpr int64_t rows = 6;
    constexpr int64_t h = 64;
    constexpr int64_t k = 2;
    constexpr int64_t tokens = 3;
    const int64_t stride = Mx8ScaleStride(h);
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx8AivCount, kMx8UbSize};
    const auto build = [&](int64_t attrK, bool withWeights) {
        const int64_t indexCount = tokens * (withWeights ? k : attrK);
        std::vector<TensorDescription> inputs(INPUT_COUNT, absent);
        inputs[EXPANDED_X_IDX] = {{{rows, h}, {rows, h}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
        inputs[EXPANDED_ROW_IDX_IDX] = {{{indexCount}, {indexCount}}, ge::DT_INT32, ge::FORMAT_ND};
        inputs[SCALES_IDX] =
            withWeights ? TensorDescription{{{tokens, k}, {tokens, k}}, ge::DT_FLOAT, ge::FORMAT_ND} : absent;
        inputs[EXPANDED_X_SCALE_IDX] = {{{rows, stride}, {rows, stride}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
        return gert::TilingContextPara("MoeFinalizeRoutingV2", inputs,
                                       {{{{tokens, h}, {tokens, h}}, ge::DT_BF16, ge::FORMAT_ND}},
                                       Mx4Attrs<Attr>(DROP_LESS_ROW, attrK), &compileInfo, "Ascend950", kMx8AivCount,
                                       kMx8UbSize, kMx8TilingDataCapacity, kA5SocInfo);
    };
    const auto tilingK = [](const TilingInfo& info) {
        return reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get())->k;
    };
    // With routing weights, K is dim 1 of scales; the attribute k may be the default 1 or a value equal to it
    for (const int64_t attrK : {1, 2}) {
        SCOPED_TRACE(testing::Message() << "with weights, attr k=" << attrK);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(build(attrK, true), info));
        EXPECT_EQ(tilingK(info), k);
    }
    // An explicit k greater than 1 that differs from dim 1 of scales is rejected
    TilingInfo rejected;
    EXPECT_FALSE(ExecuteTiling(build(3, true), rejected));
    // Without routing weights, K is the attribute k
    for (const int64_t attrK : {1, 2}) {
        SCOPED_TRACE(testing::Message() << "without weights, attr k=" << attrK);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(build(attrK, false), info));
        EXPECT_EQ(tilingK(info), attrK);
    }
    // Without routing weights, the attribute k must be positive
    EXPECT_FALSE(ExecuteTiling(build(0, false), rejected));
}

// When K is not divisible by kFactor, the last batch of the HFull strategy holds fewer routes (tailKFactor)
// than kFactor. The kernel computes the route number of each batch with a stride of kFactor, and tailKFactor
// only controls the loop count of the last batch. Two sets of tiling parameters that produce a partial tail
// batch are fixed here. The first set matches the shape of the ST cases hif4_tail2routes_* (only the last two
// routes of each token are valid) and verifies on Ascend 960 that the tail batch reads the last few routes.
TEST(MoeFinalizeRoutingHif4Tiling, HFullTailBatchCoversTheLastRoutes)
{
    constexpr uint64_t hFullLoadKey = 60000;
    constexpr uint64_t dropPadKeyStep = 10;
    struct Case {
        int64_t r;
        int64_t h;
        int64_t k;
        int64_t tokens;
        int64_t kLoop;
        int64_t kFactor;
        int64_t tailKFactor;
    };
    // 8 routes are processed in 3 batches: 3, 3 and 2 routes; 1000 routes in 48 batches with 13 in the last
    for (const auto& c : {Case{32, 8192, 8, 4, 3, 3, 2}, Case{3000, 2048, 1000, 3, 48, 21, 13}}) {
        for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
            for (const bool withWeights : {false, true}) {
                SCOPED_TRACE(testing::Message() << "r=" << c.r << " h=" << c.h << " k=" << c.k << " mode=" << mode
                                                << " weights=" << withWeights);
                optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
                TilingInfo info;
                ASSERT_TRUE(
                    ExecuteTiling(BuildHif4Para(mode, c.r, c.h, c.k, c.tokens, withWeights, compileInfo), info));
                EXPECT_EQ(info.tilingKey, hFullLoadKey + mode * dropPadKeyStep);
                const auto* data =
                    reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
                EXPECT_EQ(data->k, c.k);
                EXPECT_EQ(data->kLoop, c.kLoop);
                EXPECT_EQ(data->kFactor, c.kFactor);
                EXPECT_EQ(data->tailKFactor, c.tailKFactor);
                // Batches advance by a stride of kFactor, and the last batch holds fewer than kFactor routes
                EXPECT_EQ(c.tailKFactor, c.k - (c.kLoop - 1) * c.kFactor);
                EXPECT_LT(c.tailKFactor, c.kFactor);
            }
        }
    }
}

// The SplitH strategy splits H in units of 64-element groups: every 64 HIFLOAT4 elements share one scale, so
// the slice width and the tail slice must both fall on group boundaries, otherwise the scale and the data get
// misaligned. In the shapes below the tail slice is shorter than the regular slice width; they correspond one
// to one to the ST cases hif4_split_h_tail_* and verify on Ascend 960 that the kernel moves x1, x2, y and the
// scale by the actual slice length.
TEST(MoeFinalizeRoutingHif4Tiling, SplitHSlicesAreAlignedTo64Elements)
{
    constexpr uint64_t splitHKey = 70000;
    constexpr uint64_t dropPadKeyStep = 10;
    constexpr int64_t groupSize = 64;
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    struct Case {
        int64_t r;
        int64_t h;
        int64_t k;
        int64_t tokens;
        bool withAux; // Whether x1, x2, bias and expert_idx are provided
        bool withWeights;
    };
    for (const auto& c : {Case{32, 65536, 8, 4, true, true}, Case{8, 212992, 1, 8, false, false}}) {
        for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
            SCOPED_TRACE(testing::Message() << "r=" << c.r << " h=" << c.h << " k=" << c.k << " mode=" << mode
                                            << " aux=" << c.withAux << " weights=" << c.withWeights);
            optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
            auto para = BuildHif4Para(mode, c.r, c.h, c.k, c.tokens, c.withWeights, compileInfo);
            if (!c.withAux) {
                para.inputTensorDesc_[X1_IDX] = absent;
                para.inputTensorDesc_[X2_IDX] = absent;
                para.inputTensorDesc_[BIAS_IDX] = absent;
                para.inputTensorDesc_[EXPERT_IDX] = absent;
            }
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(para, info));
            EXPECT_EQ(info.tilingKey, splitHKey + mode * dropPadKeyStep);
            const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
            EXPECT_EQ(data->h, c.h);
            EXPECT_GT(data->hLoop, 1);
            EXPECT_EQ(data->hFactor % groupSize, 0);
            EXPECT_EQ(data->tailHFactor % groupSize, 0);
            // The tail slice is shorter than the regular ones, and all slices add up to exactly one row
            EXPECT_LT(data->tailHFactor, data->hFactor);
            EXPECT_EQ(c.h, (data->hLoop - 1) * data->hFactor + data->tailHFactor);
            // Accumulates the UB usage of the kernel from the tiling result (all single-buffered): x1, x2, y
            // and bias take hFactor BF16 each, expandedX takes hFactor / 2 bytes, the scale takes
            // (hFactor / 64) uint32_t values aligned to 32B, the routing weights take 1 slot, and the route meta
            // (row indexes, and the expert indexes / routing weights when provided) takes its fixed buffers.
            // The usage must not exceed the UB.
            const auto align32 = [](int64_t bytes) { return (bytes + 31) / 32 * 32; };
            const int64_t bf16Buffers = (c.withAux ? 3 : 0) + 1; // x1, x2, bias and y
            const int64_t usage = bf16Buffers * data->hFactor * 2 + data->hFactor / 2 +
                                  align32(data->hFactor / groupSize * 4) + (c.withWeights ? 32 : 0) +
                                  MetaBytes(c.withAux, c.withWeights);
            EXPECT_LE(usage, static_cast<int64_t>(kMx4UbSize));
        }
    }
}

// The UB budget of the routing weights is the number of weights that each loading strategy caches at the same
// time: SplitH and RowKHFullLoad cache 1 slot, HFullLoad caches kFactor slots and KHFullLoad caches K slots,
// all single-buffered.
TEST(MoeFinalizeRoutingHif4Tiling, RouteWeightBudgetFollowsKernelSlots)
{
    constexpr uint64_t rowKHFullLoadKey = 80000;
    constexpr uint64_t khFullLoadKey = 50000;
    constexpr uint64_t splitHKey = 70000;
    constexpr uint64_t dropPadKeyStep = 10;
    constexpr int64_t groupSize = 64;
    constexpr int64_t bigK = 131072;
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    const TensorDescription absent = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
        SCOPED_TRACE(testing::Message() << "mode=" << mode);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
        const auto build = [&](int64_t r, int64_t h, int64_t tokens, bool withWeights) {
            auto para = BuildHif4Para(mode, r, h, bigK, tokens, withWeights, compileInfo);
            para.inputTensorDesc_[X1_IDX] = absent;
            para.inputTensorDesc_[X2_IDX] = absent;
            para.inputTensorDesc_[BIAS_IDX] = absent;
            para.inputTensorDesc_[EXPERT_IDX] = absent;
            return para;
        };
        // 1) R=1, H=64, K=131072: RowKHFullLoad processes the routes one by one and the weights take only 1
        //    slot, so the UB is sufficient. If the budget were charged for K weights, the weights would fill the
        //    whole UB and the strategy would be judged infeasible by mistake.
        for (const bool withWeights : {false, true}) {
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(build(1, 64, 1, withWeights), info));
            EXPECT_EQ(info.tilingKey, rowKHFullLoadKey + mode * dropPadKeyStep);
            const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
            EXPECT_EQ(data->k, bigK);
            EXPECT_EQ(data->row, 1);
            EXPECT_EQ(data->hLoop, 1);
            EXPECT_EQ(data->hFactor, 64);
        }
        // 2) R=8, H=131072, K=131072: the strategies that keep the whole tensor resident do not fit, so SplitH
        //    is selected. The weight budget is again only 1 slot, so the slice width does not shrink with K and
        //    is still aligned to 64-element groups.
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(build(8, 131072, 1, true), info));
        EXPECT_EQ(info.tilingKey, splitHKey + mode * dropPadKeyStep);
        const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->k, bigK);
        EXPECT_GT(data->hLoop, 1);
        EXPECT_GT(data->hFactor, groupSize);
        EXPECT_EQ(data->hFactor % groupSize, 0);
        EXPECT_EQ(data->tailHFactor % groupSize, 0);
        EXPECT_EQ(data->h, (data->hLoop - 1) * data->hFactor + data->tailHFactor);
        // 3) HFullLoad (all auxiliary inputs and the routing weights are provided): accumulates the UB usage of
        //    the kernel from the tiling result, i.e. double-buffered expandedX / scale / bias and x1 / x2 / y
        //    plus single-buffered kFactor weight slots, which must not exceed the UB capacity.
        {
            constexpr uint64_t hFullLoadKey = 60000;
            constexpr int64_t h = 8192;
            constexpr int64_t k = 8;
            TilingInfo hFull;
            ASSERT_TRUE(ExecuteTiling(BuildHif4Para(mode, 32, h, k, 4, true, compileInfo), hFull));
            ASSERT_EQ(hFull.tilingKey, hFullLoadKey + mode * dropPadKeyStep);
            const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(hFull.tilingData.get());
            // Per route: expandedX (h/2 bytes), one row of bias (h BF16) and one row of scale (aligned to 32B)
            const int64_t bytesPerRoute = h / 2 + h * 2 + ((h / groupSize) * 4 + 31) / 32 * 32;
            const int64_t rowsBytes = 3 * data->rowFactor * h * 2; // x1、x2、y
            const int64_t weightBytes = (data->kFactor * 2 + 31) / 32 * 32;
            // The route meta buffers (row indexes, expert indexes and routing weights) are single-buffered
            EXPECT_LE(2 * (data->kFactor * bytesPerRoute + rowsBytes) + weightBytes + MetaBytes(true, true),
                      static_cast<int64_t>(kMx4UbSize));
        }
        // 4) KHFullLoad and RowKHFullLoad (all auxiliary inputs and the routing weights are provided): the UB
        //    usage of the kernel must not exceed the UB capacity. The weights take K slots and 1 slot
        //    respectively, both single-buffered.
        const auto align32 = [](int64_t bytes) { return (bytes + 31) / 32 * 32; };
        {
            constexpr int64_t h = 64;
            constexpr int64_t k = 3;
            TilingInfo khFull;
            ASSERT_TRUE(ExecuteTiling(BuildHif4Para(mode, 200000, h, k, 3, true, compileInfo), khFull));
            ASSERT_EQ(khFull.tilingKey, khFullLoadKey + mode * dropPadKeyStep);
            const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(khFull.tilingData.get());
            const int64_t rowsBytes = 3 * data->rowFactor * h * 2;
            // The route meta buffers (row indexes, expert indexes and routing weights) are single-buffered
            const int64_t usage = 2 * (k * (h / 2 + h * 2) + k * align32(h / groupSize * 4) + rowsBytes) +
                                  align32(k * 2) + MetaBytes(true, true);
            EXPECT_LE(usage, static_cast<int64_t>(kMx4UbSize));
        }
        {
            TilingInfo rowKhFull;
            ASSERT_TRUE(ExecuteTiling(BuildHif4Para(mode, 7, 64, 3, 3, true, compileInfo), rowKhFull));
            ASSERT_EQ(rowKhFull.tilingKey, rowKHFullLoadKey + mode * dropPadKeyStep);
            const auto* data =
                reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(rowKhFull.tilingData.get());
            // Resident expandedX, bias (4 experts) and scale, plus double-buffered x1 / x2 / y, 1 weight slot
            // and the route meta buffers
            const int64_t resident = align32(7 * 32) + align32(4 * 64 * 2) + align32(7 * 4);
            const int64_t usage = resident + 2 * 3 * data->rowFactor * 64 * 2 + align32(2) + MetaBytes(true, true);
            EXPECT_LE(usage, static_cast<int64_t>(kMx4UbSize));
        }
    }
}

// The byte count of bias is derived from the bias tensor itself. In dropless mode the expert count is only resolved
// later, from dim 0 of bias, so it is still 0 when the HIFLOAT4 byte counts are computed. With H = 8192 and K = 8 the
// strategy that keeps the whole tensors resident needs about 148 KiB for expanded_x, the scale, x1, x2 and y, which
// fits in the 256 KiB UB, and another 128 KiB for the eight bias rows, which does not: the bias must make the
// strategy infeasible.
TEST(MoeFinalizeRoutingHif4Tiling, BiasIsCountedInRowKHFullLoadBudget)
{
    constexpr int64_t h = 8192;
    constexpr int64_t k = 8;
    constexpr uint64_t rowKHFullLoadKey = 80000;
    for (const int64_t mode : {DROP_LESS_COL, DROP_LESS_ROW}) {
        SCOPED_TRACE(testing::Message() << "mode=" << mode);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(BuildHif4Para(mode, 4, h, k, 3, false, compileInfo), info));
        EXPECT_NE(info.tilingKey, rowKHFullLoadKey + mode * 10);
    }
}

// The byte count of a single row is overflow-checked as well. For H = 2^62 the BF16 bytes of one bias row
// (H * 2) exceed the range of int64_t, so tiling rejects the input instead of continuing with an overflowed value.
TEST(MoeFinalizeRoutingHif4Tiling, RejectsWidthWhoseRowBytesOverflow)
{
    constexpr int64_t h = static_cast<int64_t>(1) << 62;
    for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
        SCOPED_TRACE(testing::Message() << "mode=" << mode);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
        auto para = BuildHif4Para(mode, 8, h, 2, 3, false, compileInfo);
        TilingInfo rejected;
        EXPECT_FALSE(ExecuteTiling(para, rejected));
    }
}

// Infershape and aclnn both reject an empty physical input (R = 0) with a non-empty index; tiling rejects
// it as well when it resolves the physical rows.
TEST(MoeFinalizeRoutingHif4Tiling, RejectsEmptyPhysicalInputWithNonEmptyIndex)
{
    constexpr int64_t h = 128;
    optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
    using TensorDescription = gert::TilingContextPara::TensorDescription;
    // 2D: expanded_x is [0, 128], the dequantization scale is [0, 2] and the index length is 6
    {
        auto para = BuildHif4Para(DROP_LESS_ROW, 8, h, 2, 3, false, compileInfo);
        para.inputTensorDesc_[EXPANDED_X_IDX] = {{{0, h}, {0, h}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
        para.inputTensorDesc_[EXPANDED_X_SCALE_IDX] = {{{0, h / 64}, {0, h / 64}}, ge::DT_FLOAT, ge::FORMAT_ND};
        TilingInfo rejected;
        EXPECT_FALSE(ExecuteTiling(para, rejected));
    }
    // 3D: E is 0 or C is 0
    for (const auto& ec : {std::pair<int64_t, int64_t>{0, 4}, {4, 0}}) {
        SCOPED_TRACE(testing::Message() << "E=" << ec.first << " C=" << ec.second);
        auto para = BuildHif4Para(DROP_PAD_ROW, 8, h, 2, 3, false, compileInfo);
        para.inputTensorDesc_[EXPANDED_X_IDX] = {
            {{ec.first, ec.second, h}, {ec.first, ec.second, h}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
        para.inputTensorDesc_[EXPANDED_X_SCALE_IDX] = {{{0, h / 64}, {0, h / 64}}, ge::DT_FLOAT, ge::FORMAT_ND};
        TilingInfo rejected;
        EXPECT_FALSE(ExecuteTiling(para, rejected));
    }
}

// With a very large number of physical rows, the byte counts are computed and overflow-checked everywhere as
// "bytes per row * physical rows", with consistent results. For R = 2^57 and H = 64, R * (H / 2) = 2^62 and
// R * (H / 64) * 4 = 2^59 are representable, whereas computing R * H = 2^63 first overflows. The strategies
// that keep the whole tensor resident are not selected because they do not fit, and must not be judged
// feasible by mistake because of an overflowing multiplication.
TEST(MoeFinalizeRoutingHif4Tiling, LargePhysicalRowCountIsHandledConsistently)
{
    constexpr int64_t bigRows = static_cast<int64_t>(1) << 57;
    constexpr int64_t h = 64;
    constexpr int64_t k = 2;
    constexpr int64_t tokens = 3;
    constexpr uint64_t rowKHFullLoadKey = 80000;
    for (int64_t mode = DROP_LESS_COL; mode <= DROP_PAD_ROW; ++mode) {
        SCOPED_TRACE(testing::Message() << "mode=" << mode);
        optiling::MoeFinalizeRoutingCompileInfoV2 compileInfo = {kMx4AivCount, kMx4UbSize};
        auto para = BuildHif4Para(mode, bigRows, h, k, tokens, false, compileInfo);
        // With a very large expert count the byte count of bias alone overflows, so this case checks only the
        // byte counts of expanded_x and the scale and does not pass bias
        para.inputTensorDesc_[BIAS_IDX] = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        para.inputTensorDesc_[EXPERT_IDX] = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        if (mode == 1 || mode == DROP_PAD_ROW) { // drop/pad modes: column layout (1) and row layout (3)
            // The 3D shape is [E, 1, H] so that E * 1 equals the number of physical rows
            para.inputTensorDesc_[EXPANDED_X_IDX] = {
                {{bigRows, 1, h}, {bigRows, 1, h}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
        }
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        // The strategies that keep expandedX and the scale resident do not fit (R * (H / 2) bytes is far
        // larger than the UB), and must not be judged feasible by mistake because of an overflowing
        // multiplication
        EXPECT_NE(info.tilingKey, rowKHFullLoadKey + mode * 10);
        const auto* data = reinterpret_cast<const MoeFinalizeRoutingV2RegbaseTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->k, k);
        EXPECT_EQ(data->row, tokens);
    }
}
