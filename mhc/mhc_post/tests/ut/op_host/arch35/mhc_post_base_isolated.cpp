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
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/op_tiling/mhc_post_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "op_host/tiling_templates_registry.h"
#include "platform/platform_infos_def.h"
#include "log/log.h"

using namespace std;
using namespace optiling;
class MhcPostTiling : public testing::Test {};

namespace {
void ExpectTemplateShapeFailure(int32_t priority)
{
    // Select an immutable registered factory: no priority changes or global registry mutation.
    const auto& templates = Ops::Transformer::OpTiling::TilingRegistryArch::GetInstance().GetTilingTemplates(
        "MhcPost", static_cast<int32_t>(NpuArch::DAV_3510));
    auto it = templates.find(priority);
    ASSERT_NE(it, templates.end());
    ASSERT_NE(it->second, nullptr);
    gert::StorageShape xShape = {{1024, 4, 5120}, {1024, 4, 5120}};
    gert::StorageShape resShape = {{1024, 4, 4}, {1024, 4, 4}};
    gert::StorageShape outShape = {{1024, 5121}, {1024, 5121}};
    gert::StorageShape postShape = {{1024, 4}, {1024, 4}};
    gert::StorageShape yShape = xShape;
    auto makeTensor = [](const gert::StorageShape& shape, ge::DataType dtype) {
        return gert::Tensor(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                            gert::TensorPlacement::kOnHost, dtype, nullptr);
    };
    auto x = makeTensor(xShape, ge::DT_FLOAT16);
    auto res = makeTensor(resShape, ge::DT_FLOAT);
    auto out = makeTensor(outShape, ge::DT_FLOAT16);
    auto post = makeTensor(postShape, ge::DT_FLOAT);
    auto y = makeTensor(yShape, ge::DT_FLOAT16);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> specs = {
        {"ub_size", "262144"}, {"core_num", "64"}, {"vector_core_cnt", "64"}, {"ai_core_cnt", "64"}};
    platform.SetPlatformRes("AICoreSpec", specs);
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND950, NpuArch::DAV_3510};
    auto data = gert::TilingData::CreateCap(4096);
    auto workspaces = gert::ContinuousVector::Create<size_t>(16);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MhcPost")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1}, {1})
                      .InputTensors({&x, &res, &out, &post})
                      .OutputTensors({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(data.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaces.get()))
                      .Build();
    auto tiler = it->second(holder.GetContext());
    ASSERT_NE(tiler, nullptr);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    EXPECT_EQ(tiler->DoTiling(), ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0008");
    const std::map<std::string, std::string> expected = {{"param_name", "h_out"},
                                                         {"op_name", "MhcPost"},
                                                         {"incorrect_shape", "[1024, 5121]"},
                                                         {"correct_shape", "[1024, 5120]"}};
    EXPECT_EQ(reports[0].args_map, expected);
}

// Select the registered template by priority and run DoTiling directly, then assert that one fault produces
// only one ErrorManager record and that the error code / fields match exactly.
// Order of shapes/dtypes: x, h_res, h_out, h_post, y
// coreNum/ubSize are the core num and the UB size in bytes injected into the platform info.
void ExpectTemplateError(int32_t priority, const std::vector<gert::StorageShape>& shapes,
                         const std::vector<ge::DataType>& dtypes, const char* expectedCode,
                         const std::map<std::string, std::string>& expected, const std::string& coreNum = "64",
                         const std::string& ubSize = "262144")
{
    ASSERT_EQ(shapes.size(), 5U);
    ASSERT_EQ(dtypes.size(), 5U);
    const auto& templates = Ops::Transformer::OpTiling::TilingRegistryArch::GetInstance().GetTilingTemplates(
        "MhcPost", static_cast<int32_t>(NpuArch::DAV_3510));
    auto it = templates.find(priority);
    ASSERT_NE(it, templates.end());
    ASSERT_NE(it->second, nullptr);
    auto makeTensor = [](const gert::StorageShape& shape, ge::DataType dtype) {
        return gert::Tensor(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                            gert::TensorPlacement::kOnHost, dtype, nullptr);
    };
    auto x = makeTensor(shapes[0], dtypes[0]);
    auto res = makeTensor(shapes[1], dtypes[1]);
    auto out = makeTensor(shapes[2], dtypes[2]);
    auto post = makeTensor(shapes[3], dtypes[3]);
    auto y = makeTensor(shapes[4], dtypes[4]);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> specs = {
        {"ub_size", ubSize}, {"core_num", coreNum}, {"vector_core_cnt", coreNum}, {"ai_core_cnt", coreNum}};
    platform.SetPlatformRes("AICoreSpec", specs);
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    MhcPostCompileInfo compileInfo = {64, 64, platform_ascendc::SocVersion::ASCEND950, NpuArch::DAV_3510};
    auto data = gert::TilingData::CreateCap(4096);
    auto workspaces = gert::ContinuousVector::Create<size_t>(16);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MhcPost")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1}, {1})
                      .InputTensors({&x, &res, &out, &post})
                      .OutputTensors({&y})
                      .NodeInputTd(0, dtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(data.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaces.get()))
                      .Build();
    auto tiler = it->second(holder.GetContext());
    ASSERT_NE(tiler, nullptr);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    EXPECT_EQ(tiler->DoTiling(), ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, expectedCode);
    EXPECT_EQ(reports[0].args_map, expected);
}
} // namespace

TEST_F(MhcPostTiling, base_template_independently_preserves_shape_error)
{
    ExpectTemplateShapeFailure(20);
}

TEST_F(MhcPostTiling, regbase_template_independently_preserves_shape_error)
{
    ExpectTemplateShapeFailure(10);
}

// When the h_res/output dimNum of the regbase copy differs from x, EZ0011 (with correct_dim) must be reported,
// consistent with the other copies, rather than EZ0012.
TEST_F(MhcPostTiling, regbase_template_hres_dim_mismatch_reports_ez0011)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape resShape = {{128, 8, 8}, {128, 8, 8}}; // 3D, should be 4D under BSND
    gert::StorageShape outShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    gert::StorageShape yShape = xShape;
    ExpectTemplateError(
        10, {xShape, resShape, outShape, postShape, yShape},
        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16}, "EZ0011",
        {{"param_name", "h_res"}, {"op_name", "MhcPost"}, {"incorrect_dim", "3"}, {"correct_dim", "4"}});
}

// The inner CheckShape4D has already reported EZ0011 formally, so the outer "CheckShape4D failed" must not enter
// ErrorManager again (single first report).
TEST_F(MhcPostTiling, base_template_hres_dim_mismatch_reports_single_ez0011)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape resShape = {{128, 8, 8}, {128, 8, 8}};
    gert::StorageShape outShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    gert::StorageShape yShape = xShape;
    ExpectTemplateError(
        20, {xShape, resShape, outShape, postShape, yShape},
        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16}, "EZ0011",
        {{"param_name", "h_res"}, {"op_name", "MhcPost"}, {"incorrect_dim", "3"}, {"correct_dim", "4"}});
}

// The inner CheckDataType has already reported EZ0019 formally, so the outer "CheckDataType failed" must not
// enter ErrorManager again (single first report).
// The actual value of incorrect_dtype is what the source passes in, Ops::Base::ToString(ge::DT_FLOAT16). The
// expected value is built with the same function instead of a hard-coded literal (in opbase log.cpp that function
// outputs the lower-case string of DataTypeToSerialString).
TEST_F(MhcPostTiling, base_template_invalid_hres_dtype_reports_single_ez0019)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape resShape = {{1, 128, 8, 8}, {1, 128, 8, 8}};
    gert::StorageShape outShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    gert::StorageShape yShape = xShape;
    ExpectTemplateError(20, {xShape, resShape, outShape, postShape, yShape},
                        {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16}, "EZ0019",
                        {{"param_name", "h_res"},
                         {"op_name", "MhcPost"},
                         {"incorrect_dtype", Ops::Base::ToString(ge::DT_FLOAT16)},
                         {"correct_dtype", "DT_FLOAT"}});
}

// When an input contains a non-positive dimension, the inner CheckInputShapePositive has already reported EZ0009
// formally; the inner CheckShapeAllPositive and the outer CheckParam only print PLOG, so the whole path has
// only one first error in ErrorManager.
// All shapes are consistent with each other (d_=0), so CheckShapeConsistency is passed and
// CheckShapeAllPositive is reached directly.
void ExpectNonPositiveDimReportsSingleEz0009(int32_t priority)
{
    gert::StorageShape xShape = {{1, 128, 8, 0}, {1, 128, 8, 0}};
    gert::StorageShape resShape = {{1, 128, 8, 8}, {1, 128, 8, 8}};
    gert::StorageShape outShape = {{1, 128, 0}, {1, 128, 0}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    gert::StorageShape yShape = xShape;
    ExpectTemplateError(priority, {xShape, resShape, outShape, postShape, yShape},
                        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16}, "EZ0009",
                        {{"param_name", "input"},
                         {"op_name", "MhcPost"},
                         {"incorrect_shape", "0"},
                         {"reason", "shape dimension value must be positive"}});
}

TEST_F(MhcPostTiling, base_template_non_positive_dim_reports_single_ez0009)
{
    ExpectNonPositiveDimReportsSingleEz0009(20);
}

TEST_F(MhcPostTiling, regbase_template_non_positive_dim_reports_single_ez0009)
{
    ExpectNonPositiveDimReportsSingleEz0009(10);
}

// The outer wrapper GetShapeAttrsInfo->CheckParam of the nohres copy used to be a formal macro as well, so a
// failure path through CheckParam produced a double first report ("inner check EZ0009 + outer EZ0009"). After
// switching to OP_LOGE_WITHOUT_REPORT only the single first error of CheckInputShapePositive remains. The input
// layout of nohres is x=0, h_out=1, h_post=2, h_post_full=3 (CheckParam only checks 0/1/2); all shapes are
// consistent with each other (d_=0), so CheckShapeConsistency is passed.
TEST_F(MhcPostTiling, nohres_template_non_positive_dim_reports_single_ez0009)
{
    gert::StorageShape xShape = {{1, 128, 8, 0}, {1, 128, 8, 0}};
    gert::StorageShape hOutShape = {{1, 128, 0}, {1, 128, 0}};
    gert::StorageShape hPostShape = {{1, 128, 8}, {1, 128, 8}};
    gert::StorageShape hPostFullShape = xShape;
    gert::StorageShape yShape = xShape;
    ExpectTemplateError(5, {xShape, hOutShape, hPostShape, hPostFullShape, yShape},
                        {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16}, "EZ0009",
                        {{"param_name", "input"},
                         {"op_name", "MhcPost"},
                         {"incorrect_shape", "0"},
                         {"reason", "shape dimension value must be positive"}});
}

// The faker cannot build a case where the context is valid but PlatformInfo is null; that branch is guaranteed
// by the framework contract and is not unit tested.

// When the core num or UB size is 0, the tiling calculation would divide by zero or loop forever. After reading
// them, GetPlatformInfo must report EZ1008 formally (opName/reason), and this must be the only first error on the
// whole failure path. The inputs reuse the valid shape/dtype of each copy; only the core num / UB size injected
// into the platform info are set to 0.
void ExpectZeroPlatformValueReportsSingleEz1008(int32_t priority, const std::vector<gert::StorageShape>& shapes,
                                                const std::vector<ge::DataType>& dtypes)
{
    const std::map<std::string, std::string> expected = {
        {"opName", "MhcPost"}, {"reason", "num of core or ub size obtained from platform info is 0."}};
    ExpectTemplateError(priority, shapes, dtypes, "EZ1008", expected, "0", "262144");
    ExpectTemplateError(priority, shapes, dtypes, "EZ1008", expected, "64", "0");
}

TEST_F(MhcPostTiling, base_template_zero_platform_value_reports_single_ez1008)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape resShape = {{1, 128, 8, 8}, {1, 128, 8, 8}};
    gert::StorageShape outShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    ExpectZeroPlatformValueReportsSingleEz1008(
        20, {xShape, resShape, outShape, postShape, xShape},
        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16});
}

TEST_F(MhcPostTiling, regbase_template_zero_platform_value_reports_single_ez1008)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape resShape = {{1, 128, 8, 8}, {1, 128, 8, 8}};
    gert::StorageShape outShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape postShape = {{1, 128, 8}, {1, 128, 8}};
    ExpectZeroPlatformValueReportsSingleEz1008(
        10, {xShape, resShape, outShape, postShape, xShape},
        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16});
}

// Input layout of nohres: x=0, h_out=1, h_post=2, h_post_full=3 (h_post_full is not involved in the shape check)
TEST_F(MhcPostTiling, nohres_template_zero_platform_value_reports_single_ez1008)
{
    gert::StorageShape xShape = {{1, 128, 8, 128}, {1, 128, 8, 128}};
    gert::StorageShape hOutShape = {{1, 128, 128}, {1, 128, 128}};
    gert::StorageShape hPostShape = {{1, 128, 8}, {1, 128, 8}};
    ExpectZeroPlatformValueReportsSingleEz1008(
        5, {xShape, hOutShape, hPostShape, xShape, xShape},
        {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16});
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
