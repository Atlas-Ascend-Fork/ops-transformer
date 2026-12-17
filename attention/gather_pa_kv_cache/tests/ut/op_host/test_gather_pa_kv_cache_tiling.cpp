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
#include <map>
#include <memory>
#include <gtest/gtest.h>
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/gather_pa_kv_cache_tiling.h"

using namespace std;
using namespace ge;

class GatherPaKvCacheTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GatherPaKvCacheTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "GatherPaKvCacheTiling TearDown" << std::endl;
    }
};

TEST_F(GatherPaKvCacheTiling, TilingParseUsesRegisteredCompileInfo)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto opImpl = registry->GetOpImpl("GatherPaKvCache");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->compile_info_creator, nullptr);
    ASSERT_NE(opImpl->compile_info_deleter, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    std::unique_ptr<void, decltype(opImpl->compile_info_deleter)> owner(opImpl->compile_info_creator(),
                                                                        opImpl->compile_info_deleter);
    auto* compileInfo = static_cast<optiling::GatherPaKvCacheCompileInfo*>(owner.get());
    ASSERT_NE(compileInfo, nullptr);
    // A partial write to coreNum must not pass just because the creator zero-initialized it.
    compileInfo->coreNum = std::numeric_limits<uint64_t>::max();

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
    std::map<std::string, std::string> soc = {{"ai_core_cnt", "20"},
                                              {"cube_core_cnt", "20"},
                                              {"vector_core_cnt", "40"},
                                              {"core_type_list", "CubeCore,VectorCore"}};
    std::map<std::string, std::string> spec = {{"ub_size", "196608"}};
    platformInfo.SetPlatformRes("version", version);
    platformInfo.SetPlatformRes("SoCInfo", soc);
    platformInfo.SetPlatformRes("AICoreSpec", spec);

    gert::OpTilingParseContextBuilder builder;
    auto holder = builder.OpName("GatherPaKvCache")
                      .OpType("GatherPaKvCache")
                      .IONum(7, 2)
                      .CompiledJson("{}")
                      .CompiledInfo(compileInfo)
                      .PlatformInfo(&platformInfo)
                      .Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(context)), ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo->coreNum, 40U);
    EXPECT_GT(compileInfo->ubSize, 0U);
}

TEST_F(GatherPaKvCacheTiling, GatherPaKvCacheTiling_test_case0)
{
    optiling::GatherPaKvCacheCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GatherPaKvCache",
        {
            {{{30, 101, 128, 32}, {30, 101, 128, 32}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, // keyCache
            {{{30, 127, 128, 32}, {30, 127, 128, 32}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, // valueCache
            {{{36, 8}, {36, 8}}, ge::DT_INT32, ge::FORMAT_ND},                              // blocktables
            {{{36}, {36}}, ge::DT_INT32, ge::FORMAT_ND},                                    // seqLens
            {{{18933, 3232}, {18933, 3232}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ},           // key
            {{{18933, 4064}, {18933, 4064}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ},           // value
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},                                      // seqOffset

        },
        {
            {{{18933, 3232}, {18933, 3232}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, // key
            {{{18933, 4064}, {18933, 4064}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, // value
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"is_seq_lens_cumsum", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 577;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

static gert::TilingContextPara MakeNdFp16Context(void* compileInfo, const char* socVersion)
{
    return gert::TilingContextPara(
        "GatherPaKvCache",
        {
            {{{128, 128, 16, 144}, {128, 128, 16, 144}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // keyCache
            {{{128, 128, 16, 128}, {128, 128, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // valueCache
            {{{16, 12}, {16, 12}}, ge::DT_INT32, ge::FORMAT_ND},                         // blocktables
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},                                 // seqLens
            {{{8931, 16, 144}, {8931, 16, 144}}, ge::DT_FLOAT16, ge::FORMAT_ND},         // key
            {{{8931, 16, 128}, {8931, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},         // value
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},                                 // seqOffset

        },
        {
            {{{8931, 16, 144}, {8931, 16, 144}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // key
            {{{8931, 16, 128}, {8931, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // value
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"is_seq_lens_cumsum", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        compileInfo, socVersion);
}

TEST_F(GatherPaKvCacheTiling, GatherPaKvCacheTiling_test_case1)
{
    optiling::GatherPaKvCacheCompileInfo compileInfo;
    const auto tilingContextPara = MakeNdFp16Context(&compileInfo, "Ascend910B");
    uint64_t expectTilingKey = 619;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

TEST_F(GatherPaKvCacheTiling, nd_fp16_tiling_on_ascend950)
{
    optiling::GatherPaKvCacheCompileInfo compileInfo{};
    const auto tilingContextPara = MakeNdFp16Context(&compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 1101);
}

TEST_F(GatherPaKvCacheTiling, seq_lens_mismatch_reports_one_external_error_on_ascend950)
{
    constexpr size_t seqLensIndex = 3;
    optiling::GatherPaKvCacheCompileInfo compileInfo{};
    auto tilingContextPara = MakeNdFp16Context(&compileInfo, "Ascend950");
    tilingContextPara.inputTensorDesc_[seqLensIndex].shape_ = {{15}, {15}};
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    (void)errorManager.GetRawErrorMessages();

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);

    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0010");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "seq_lens, block_tables");
    EXPECT_NE(
        errors[0].args_map.at("reason").find("seq_lens.shape[0] must be 16 for block_tables.shape[0]=16, but got 15"),
        std::string::npos);
}

TEST_F(GatherPaKvCacheTiling, GatherPaKvCacheTiling_test_case2)
{
    optiling::GatherPaKvCacheCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GatherPaKvCache",
        {
            {{{128, 128, 16, 144}, {128, 128, 16, 144}}, ge::DT_INT8, ge::FORMAT_ND}, // keyCache
            {{{128, 128, 16, 128}, {128, 128, 16, 128}}, ge::DT_INT8, ge::FORMAT_ND}, // valueCache
            {{{16, 12}, {16, 12}}, ge::DT_INT32, ge::FORMAT_ND},                      // blocktables
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},                              // seqLens
            {{{9547, 16, 144}, {9547, 16, 144}}, ge::DT_INT8, ge::FORMAT_ND},         // key
            {{{9547, 16, 128}, {9547, 16, 128}}, ge::DT_INT8, ge::FORMAT_ND},         // value
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},                              // seqOffset

        },
        {
            {{{9547, 16, 144}, {9547, 16, 144}}, ge::DT_INT8, ge::FORMAT_ND}, // key
            {{{9547, 16, 128}, {9547, 16, 128}}, ge::DT_INT8, ge::FORMAT_ND}, // value
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"is_seq_lens_cumsum", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 618;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}
