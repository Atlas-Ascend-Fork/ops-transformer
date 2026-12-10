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
#include <filesystem>
#include "../flash_mla_param.h"
#include "tiling_case_executor.h"
#include "../../../../op_kernel/utils/flash_mla_config.h"
#include "../../../../op_host/flash_mla_kernel_config.h"

namespace FlashMlaUT {

class FlashMlaArch35TilingTest : public testing::TestWithParam<FlashMlaTilingUtParam> {};

TEST_P(FlashMlaArch35TilingTest, tiling)
{
    auto param = GetParam();

    gert::TilingContextPara tilingContextPara(
        "FlashMla",
        {
            param.q,
            param.k_cache,
            param.block_table,
            param.cache_seqlens,
            param.cu_seqlens_q,
            param.seqused_q,
            param.sinks,
            param.attn_mask,
            param.metadata,
        },
        {param.attn_out, param.softmax_lse},
        {
            {"head_dim_v", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.head_dim_v)},
            {"softmax_scale", Ops::Transformer::AnyValue::CreateFrom<float>(param.softmax_scale)},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.mask_mode)},
            {"win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.win_left)},
            {"win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.win_right)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_q)},
            {"max_seqlen_kv", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_kv)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_q)},
            {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_kv)},
            {"layout_out", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_out)},
            {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.return_softmax_lse)},
        },
        param.inputInstance, param.outputInstance, &param.compileInfo, "Ascend950", 64, 262144, 8192);

    ExecuteTestCase(tilingContextPara, param.expectResult, UINT64_MAX, "", {}, 0, true);
}

INSTANTIATE_TEST_SUITE_P(FlashMla, FlashMlaArch35TilingTest,
                         testing::ValuesIn(GetCasesFromCsv<FlashMlaTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
                         PrintCaseInfoString<FlashMlaTilingUtParam>);

INSTANTIATE_TEST_SUITE_P(
    FlashMlaStride, FlashMlaArch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<FlashMlaTilingUtParam>(
        std::filesystem::path(__FILE__).replace_filename("test_flash_mla_tiling_stride.csv").string())),
    PrintCaseInfoString<FlashMlaTilingUtParam>);

TEST(FlashMlaScheduleTest, Arch35UsesStaticBoundsAndAvailableCores)
{
    constexpr auto tile = FlashMlaConfig::ARCH35;
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 1, 1, 8, 12, 112, tile.m, tile.s2), 1U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 1, 1, 8, 13, 112, tile.m, tile.s2), 2U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 1, 1, 8, 12, 113, tile.m, tile.s2), 2U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 3, 1, 8, 13, 113, tile.m, tile.s2), 12U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 128, 1, 8, 100, 100, tile.m, tile.s2), 28U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(28, 1, 1, 8, 12, -1, tile.m, tile.s2), 28U);
}

TEST(FlashMlaScheduleTest, Arch92UsesStaticBoundsAndAvailableCores)
{
    constexpr auto tile = FlashMlaConfig::ARCH92;
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(65, 1, 1, 64, 1, 131072, tile.m, tile.s2), 65U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(185, 1, 1, 64, 1, 131072, tile.m, tile.s2), 185U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(128, 1, 1, 64, 1, 128, tile.m, tile.s2), 1U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(128, 1, 1, 64, 1, 129, tile.m, tile.s2), 2U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(96, 128, 1, 64, 100, 100, tile.m, tile.s2), 96U);
    EXPECT_EQ(FlashMlaConfig::GetMaxUsedAicCores(128, 1, 1, 64, -1, 128, tile.m, tile.s2), 128U);
}

} // namespace FlashMlaUT
