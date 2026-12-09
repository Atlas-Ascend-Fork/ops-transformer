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
#include <string>
#include <vector>

#include "../../../op_host/op_tiling/text_gated_residual_grad_tiling.h"
#include "../../../op_kernel/arch35/text_gated_residual_grad_pipeline_arch35.h"
#include "../../../op_kernel/arch35/text_gated_residual_grad_tiling_data_arch35.h"
#include "securec.h"
#include "tiling_case_executor.h"

namespace {
namespace hcgrad = TextGatedResidualGrad;

constexpr int64_t CHANNELS = hcgrad::HC_GRAD_TUNED_CHANNELS;
constexpr int64_t HIDDEN = hcgrad::HC_GRAD_TUNED_HIDDEN_SIZE;
constexpr int64_t PROJECTION = hcgrad::HC_GRAD_TUNED_PROJECTION_SIZE;
constexpr int64_t FEATURES = CHANNELS * HIDDEN;
constexpr int64_t CHUNK_ROWS = hcgrad::HC_GRAD_CHUNK_ROWS;
constexpr uint64_t DEFAULT_A2_CUBE_CORES = 20U;
constexpr uint64_t A2_CUBE_COUNTS_TO_TEST[] = {DEFAULT_A2_CUBE_CORES, 24U};

testing::AssertionResult GetTiling(int64_t tokens, bool a5, ge::DataType dtype,
                                   TextGatedResidualGradTilingDataArch35& data,
                                   uint64_t a2CubeCores = DEFAULT_A2_CUBE_CORES)
{
    using Tensor = gert::TilingContextPara::TensorDescription;
    const std::vector<Tensor> inputs = {
        {{{1, tokens, HIDDEN}, {1, tokens, HIDDEN}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, FEATURES}, {1, tokens, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{PROJECTION, FEATURES}, {PROJECTION, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{FEATURES, PROJECTION}, {FEATURES, PROJECTION}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, CHANNELS}, {1, tokens, CHANNELS}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{1, tokens, PROJECTION}, {1, tokens, PROJECTION}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, FEATURES}, {1, tokens, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, CHANNELS}, {1, tokens, CHANNELS}}, dtype, ge::FORMAT_ND},
        {{{CHANNELS, FEATURES}, {CHANNELS, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{FEATURES}, {FEATURES}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{1, tokens, CHANNELS}, {1, tokens, CHANNELS}}, dtype, ge::FORMAT_ND},
    };
    const std::vector<Tensor> outputs = {
        {{{1, tokens, FEATURES}, {1, tokens, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{PROJECTION, FEATURES}, {PROJECTION, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{FEATURES, PROJECTION}, {FEATURES, PROJECTION}}, dtype, ge::FORMAT_ND},
        {{{CHANNELS, FEATURES}, {CHANNELS, FEATURES}}, dtype, ge::FORMAT_ND},
        {{{FEATURES}, {FEATURES}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    optiling::TextGatedResidualGradCompileInfo compileInfo{};
    const char* soc = a5 ? "Ascend950" : "Ascend910B";
    const uint64_t cubeCores = a5 ? 28U : a2CubeCores;
    const uint64_t vectorCores = cubeCores * hcgrad::HC_GRAD_AIV_PER_AIC;
    const uint64_t ubBytes = a5 ? 262144U : 196608U;
    gert::TilingContextPara context("TextGatedResidualGrad", inputs, outputs,
                                    {{"channels", Ops::Transformer::AnyValue::CreateFrom<int64_t>(CHANNELS)}},
                                    &compileInfo, soc, cubeCores, ubBytes, sizeof(data));
    if (a5) {
        context.socInfoString_ = R"({"hardware_info":{"UB_SIZE":262144,"L1_SIZE":524288,)"
                                 R"("L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":262144,)"
                                 R"("CORE_NUM":28,"cube_core_cnt":28,"vector_core_cnt":56,"socVersion":"Ascend950"}})";
    } else {
        context.socInfoString_ = R"({"hardware_info":{"UB_SIZE":196608,"L2_SIZE":33554432,"L1_SIZE":524288,)"
                                 R"("L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":131072,"CORE_NUM":)" +
                                 std::to_string(cubeCores) + R"(,"cube_core_cnt":)" + std::to_string(cubeCores) +
                                 R"(,"vector_core_cnt":)" + std::to_string(vectorCores) +
                                 R"(,"socVersion":"Ascend910B"}})";
    }

    TilingInfo info;
    if (!ExecuteTiling(context, info)) {
        return testing::AssertionFailure() << "Tiling failed for " << soc << " with " << tokens << " tokens";
    }
    if (info.tilingDataSize != sizeof(data) || info.workspaceSizes.size() != 1U) {
        return testing::AssertionFailure() << "Unexpected tiling data size " << info.tilingDataSize
                                           << " or workspace count " << info.workspaceSizes.size();
    }
    if (memcpy_s(&data, sizeof(data), info.tilingData.get(), info.tilingDataSize) != EOK) {
        return testing::AssertionFailure()
               << "Failed to copy tiling data for " << soc << " with " << tokens << " tokens";
    }
    EXPECT_EQ(info.blockNum, cubeCores);
    EXPECT_EQ(data.aicNum, cubeCores);
    EXPECT_EQ(data.aivNum, vectorCores);
    EXPECT_EQ(data.n, tokens);
    EXPECT_GE(info.workspaceSizes.front(), data.workspaceSize);
    return testing::AssertionSuccess();
}

TEST(TextGatedResidualGradTiling, A2PacksACompleteChunkOfOperands)
{
    for (const uint64_t cubeCores : A2_CUBE_COUNTS_TO_TEST) {
        SCOPED_TRACE(cubeCores);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(3 * CHUNK_ROWS, false, ge::DT_BF16, data, cubeCores));
        EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
        EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
        EXPECT_EQ(data.xnPanelRows, 0U);
        ASSERT_NE(data.weightPackOffset, 0U);
        const auto pack =
            hcgrad::BuildHcGradA2WeightNzLayout(data.weightPackOffset, CHUNK_ROWS, CHANNELS, PROJECTION, FEATURES);
        EXPECT_EQ(pack.wUp, data.weightPackOffset);
        EXPECT_GE(pack.act - pack.wUp, FEATURES * PROJECTION * sizeof(uint16_t));
        EXPECT_GE(pack.packed - pack.act, CHUNK_ROWS * PROJECTION * sizeof(uint16_t));
        EXPECT_EQ(pack.end, static_cast<uint64_t>(data.workspaceSize));
        EXPECT_FALSE(data.panelG56);
    }
}

TEST(TextGatedResidualGradTiling, A2PacksOperandsForUnevenVectorGroups)
{
    constexpr uint64_t cubeCores = 21U;
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(3 * CHUNK_ROWS, false, ge::DT_BF16, data, cubeCores));
    EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
    EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
    EXPECT_NE(data.weightPackOffset, 0U);
}

TEST(TextGatedResidualGradTiling, A2SingleTaskCanWriteTheWeightAccumulatorsDirectly)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(63, false, ge::DT_FLOAT16, data));
    EXPECT_EQ(data.taskCount, 1);
    EXPECT_TRUE(data.directWeightOutput);
    EXPECT_EQ(data.xnPanelRows, 0U);
    EXPECT_EQ(data.weightPackOffset, 0U);
    EXPECT_EQ(data.workspaceSlots, 1);
}

TEST(TextGatedResidualGradTiling, A2UsesOneTokenSlotAsThePanelPitchForAnUnalignedTail)
{
    for (const uint64_t cubeCores : A2_CUBE_COUNTS_TO_TEST) {
        SCOPED_TRACE(cubeCores);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(CHUNK_ROWS + 1, false, ge::DT_BF16, data, cubeCores));
        EXPECT_EQ(data.fullBatchRows, 0);
        EXPECT_GT(data.taskCount, 1);
        EXPECT_EQ(data.xnPanelRows, data.taskRows);
    }
}

TEST(TextGatedResidualGradTiling, A5KeepsFullAndTailChunksInTheSameWorkspace)
{
    constexpr int64_t tail = 1024;
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(CHUNK_ROWS + tail, true, ge::DT_FLOAT16, data));
    EXPECT_EQ(data.vectorUbBytes, hcgrad::HC_GRAD_VECTOR_UB_FALLBACK);
    EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
    EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
    EXPECT_EQ(data.n % data.fullBatchRows, tail);
    EXPECT_EQ(data.splitkFactor, 1);
    EXPECT_TRUE(data.panelG56);
    EXPECT_EQ(data.xnPanelRows, 0U);
    EXPECT_EQ(data.weightPackOffset, 0U);
    EXPECT_FALSE(data.directWeightOutput);
}

TEST(TextGatedResidualGradTiling, A5SmallShapeUsesTheTokenSchedule)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(64, true, ge::DT_BF16, data));
    EXPECT_EQ(data.fullBatchRows, 0);
    EXPECT_GT(data.scheduleBeatCount, 0);
    EXPECT_EQ(data.xnPanelRows, 0U);
    EXPECT_EQ(data.weightPackOffset, 0U);
    EXPECT_FALSE(data.panelG56);
    EXPECT_FALSE(data.preparedG56);
    EXPECT_FALSE(data.c1aToUb);
}
} // namespace
