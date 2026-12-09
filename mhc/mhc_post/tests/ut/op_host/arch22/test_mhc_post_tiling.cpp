/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../../op_host/op_tiling/mhc_post_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_common/op_host/util/op_const_def.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace optiling;

constexpr char kSocVersion910B[] = "Ascend910B";

class MhcPostTilingArch22 : public testing::Test {};

TEST_F(MhcPostTilingArch22, test_mhc_post_3d_fp16_success)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara("MhcPost",
                                              {
                                                  // input info: x, h_res, h_out, h_post
                                                  {{{1024, 4, 5120}, {1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4, 4}, {1024, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1024, 5120}, {1024, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1024, 4}, {1024, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  // output info
                                                  {{{1024, 4, 5120}, {1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  // attr
                                              },
                                              &compileInfo, kSocVersion910B);
    uint64_t expectTilingKey = 1;
    string expectTilingDataStr = "4 5120 64 48 48 1 1024 1 2048 3 1024 1024 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces);
}

TEST_F(MhcPostTilingArch22, test_mhc_post_4d_fp16_success)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara(
        "MhcPost",
        {
            // input info: x, h_res, h_out, h_post
            {{{1, 1024, 4, 5120}, {1, 1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1024, 4, 4}, {1, 1024, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1024, 5120}, {1, 1024, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1024, 4}, {1, 1024, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // output info
            {{{1, 1024, 4, 5120}, {1, 1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            // attr
        },
        &compileInfo, kSocVersion910B);
    uint64_t expectTilingKey = 1;
    string expectTilingDataStr = "4 5120 64 48 48 1 1024 1 2048 3 1024 1024 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingDataStr, expectWorkspaces);
}

TEST_F(MhcPostTilingArch22, test_mhc_post_3d_n6_invalid)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara("MhcPost",
                                              {
                                                  // input info: x, h_res, h_out, h_post
                                                  {{{512, 6, 2048}, {512, 6, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 6, 6}, {512, 6, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{512, 2048}, {512, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 6}, {512, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  // output info
                                                  {{{512, 6, 2048}, {512, 6, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  // attr
                                              },
                                              &compileInfo, kSocVersion910B);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcPostTilingArch22, test_mhc_post_invalid_n)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara("MhcPost",
                                              {
                                                  // input info: x, h_res, h_out, h_post
                                                  {{{512, 7, 2048}, {512, 7, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 7, 7}, {512, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{512, 2048}, {512, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 7}, {512, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  // output info
                                                  {{{512, 7, 2048}, {512, 7, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  // attr
                                              },
                                              &compileInfo, kSocVersion910B);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MhcPostTilingArch22, test_mhc_post_invalid_d)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara("MhcPost",
                                              {
                                                  // input info: x, h_res, h_out, h_post
                                                  {{{512, 4, 30000}, {512, 4, 30000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 4, 4}, {512, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{512, 30000}, {512, 30000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{512, 4}, {512, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  // output info
                                                  {{{512, 4, 30000}, {512, 4, 30000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  // attr
                                              },
                                              &compileInfo, kSocVersion910B);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// The outer wrapper GetShapeAttrsInfo->CheckParam of the arch22 copy used to be a formal macro as well, so a
// failure path through CheckParam produced a double first report ("inner check EZ0009 + outer EZ0009"). After
// switching to OP_LOGE_WITHOUT_REPORT only the single first error of CheckInputShapePositive remains. CheckParam
// of arch22 runs CheckShapeAllPositive first; all shapes are consistent with each other (d_=0), so the
// non-positive dimension check is reached directly.
TEST_F(MhcPostTilingArch22, test_mhc_post_non_positive_dim_reports_single_ez0009)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara("MhcPost",
                                              {
                                                  // input info: x, h_res, h_out, h_post
                                                  {{{1, 128, 8, 0}, {1, 128, 8, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 128, 8, 8}, {1, 128, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 128, 0}, {1, 128, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 128, 8}, {1, 128, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  // output info
                                                  {{{1, 128, 8, 0}, {1, 128, 8, 0}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  // attr
                                              },
                                              &compileInfo, kSocVersion910B);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0009");
    ASSERT_EQ(reports[0].args_map.at("param_name"), "input");
    ASSERT_EQ(reports[0].args_map.at("op_name"), "MhcPost");
    ASSERT_EQ(reports[0].args_map.at("incorrect_shape"), "0");
    ASSERT_EQ(reports[0].args_map.at("reason"), "shape dimension value must be positive");
}

// When the core num or UB size is 0, the tiling calculation would divide by zero or loop forever. After reading
// them, GetPlatformInfo must report EZ1008 formally (opName/reason), and this must be the only first error on the
// whole failure path. The inputs reuse the 4D success case; only the core num / UB size of the platform are
// replaced.
static void ExpectZeroPlatformValueReportsSingleEz1008(uint64_t coreNum, uint64_t ubSize)
{
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND910B, Ops::Base::DAV_3002};
    gert::TilingContextPara tilingContextPara(
        "MhcPost",
        {
            // input info: x, h_res, h_out, h_post
            {{{1, 1024, 4, 5120}, {1, 1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1024, 4, 4}, {1, 1024, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1024, 5120}, {1, 1024, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1024, 4}, {1, 1024, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // output info
            {{{1, 1024, 4, 5120}, {1, 1024, 4, 5120}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            // attr
        },
        &compileInfo, kSocVersion910B, coreNum, ubSize);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ1008");
    ASSERT_EQ(reports[0].args_map.at("opName"), "MhcPost");
    ASSERT_EQ(reports[0].args_map.at("reason"), "num of core or ub size obtained from platform info is 0.");
}

TEST_F(MhcPostTilingArch22, test_mhc_post_zero_platform_value_reports_single_ez1008)
{
    ExpectZeroPlatformValueReportsSingleEz1008(0U, 262144U);
    // The platform library subtracts 256 bytes from the configured UB size, so 256 is injected to make the source
    // read 0 (injecting 0 would underflow).
    ExpectZeroPlatformValueReportsSingleEz1008(64U, 256U);
}
