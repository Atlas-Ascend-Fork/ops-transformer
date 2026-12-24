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
constexpr int64_t SHORT_UNALIGNED_TOKENS = 63;
constexpr int64_t HIDDEN_WITH_VECTOR_TAIL = 2000;
constexpr int64_t HIDDEN_ALIGNED = 2048;
constexpr int64_t LAST_A2_PACKED_HIDDEN = 2576;
constexpr int64_t FIRST_A2_UNPACKED_HIDDEN = LAST_A2_PACKED_HIDDEN + hcgrad::HC_GRAD_VECTOR_ALIGN;
constexpr uint64_t DEFAULT_A2_CUBE_CORES = 20U;
constexpr uint64_t A2_CUBE_COUNTS_TO_TEST[] = {DEFAULT_A2_CUBE_CORES, 24U};

struct Projection {
    int64_t channels{CHANNELS};
    int64_t width{PROJECTION};
    bool gate{true};
    bool gamma{true};
};

testing::AssertionResult GetTiling(int64_t tokens, bool a5, ge::DataType dtype,
                                   TextGatedResidualGradTilingDataArch35& data,
                                   uint64_t a2CubeCores = DEFAULT_A2_CUBE_CORES, int64_t hidden = HIDDEN,
                                   Projection shape = {})
{
    using Tensor = gert::TilingContextPara::TensorDescription;
    const int64_t features = shape.channels * hidden;
    std::vector<Tensor> inputs = {
        {{{1, tokens, hidden}, {1, tokens, hidden}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, features}, {1, tokens, features}}, dtype, ge::FORMAT_ND},
        {{{shape.width, features}, {shape.width, features}}, dtype, ge::FORMAT_ND},
        {{{features, shape.width}, {features, shape.width}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, shape.channels}, {1, tokens, shape.channels}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{1, tokens, shape.width}, {1, tokens, shape.width}}, dtype, ge::FORMAT_ND},
        {{{1, tokens, features}, {1, tokens, features}}, dtype, ge::FORMAT_ND},
    };
    std::vector<Tensor> outputs = {
        {{{1, tokens, features}, {1, tokens, features}}, dtype, ge::FORMAT_ND},
        {{{shape.width, features}, {shape.width, features}}, dtype, ge::FORMAT_ND},
        {{{features, shape.width}, {features, shape.width}}, dtype, ge::FORMAT_ND},
    };
    const gert::StorageShape gate{{1, tokens, shape.channels}, {1, tokens, shape.channels}};
    if (shape.gate) {
        const gert::StorageShape weights{{shape.channels, features}, {shape.channels, features}};
        inputs.emplace_back(gate, dtype, ge::FORMAT_ND);
        inputs.emplace_back(weights, dtype, ge::FORMAT_ND);
        outputs.emplace_back(weights, dtype, ge::FORMAT_ND);
    }
    if (shape.gamma) {
        const gert::StorageShape gamma{{features}, {features}};
        inputs.emplace_back(gamma, ge::DT_FLOAT, ge::FORMAT_ND);
        outputs.emplace_back(gamma, ge::DT_FLOAT, ge::FORMAT_ND);
    }
    if (shape.gate) {
        inputs.emplace_back(gate, dtype, ge::FORMAT_ND);
    }
    const uint32_t hasGate = shape.gate;
    const uint32_t hasGamma = shape.gamma;
    optiling::TextGatedResidualGradCompileInfo compileInfo{};
    const char* soc = a5 ? "Ascend950" : "Ascend910B";
    const uint64_t cubeCores = a5 ? 28U : a2CubeCores;
    const uint64_t vectorCores = cubeCores * hcgrad::HC_GRAD_AIV_PER_AIC;
    const uint64_t ubBytes = a5 ? 262144U : 196608U;
    gert::TilingContextPara context("TextGatedResidualGrad", inputs, outputs,
                                    {{"channels", Ops::Transformer::AnyValue::CreateFrom<int64_t>(shape.channels)}},
                                    {1, 1, 1, 1, 1, 1, 1, hasGate, hasGate, hasGamma, hasGate},
                                    {1, 1, 1, hasGate, hasGamma}, &compileInfo, soc, cubeCores, ubBytes, sizeof(data));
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

TEST(TextGatedResidualGradTiling, A2PacksEveryAlignedProjectionWidth)
{
    constexpr int64_t step = hcgrad::HC_GRAD_GATE_ALIGN;
    TextGatedResidualGradTilingDataArch35 model{};
    ASSERT_TRUE(GetTiling(CHUNK_ROWS, false, ge::DT_BF16, model, DEFAULT_A2_CUBE_CORES, HIDDEN_ALIGNED));
    for (int64_t width = step; width <= hcgrad::HC_GRAD_MAX_PROJECTION; width += step) {
        SCOPED_TRACE(width);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(
            GetTiling(CHUNK_ROWS, false, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, HIDDEN_ALIGNED, {CHANNELS, width}));
        EXPECT_EQ(data.r, width);
        EXPECT_EQ(data.taskRows, model.taskRows);
        EXPECT_EQ(data.taskCount, model.taskCount);
        EXPECT_EQ(data.vectorRowBlock, model.vectorRowBlock);
        EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
        EXPECT_TRUE(data.recomputeDirect);
        ASSERT_NE(data.weightPackOffset, 0U);
        const auto pack =
            hcgrad::BuildHcGradA2WeightNzLayout(data.weightPackOffset, CHUNK_ROWS, CHANNELS, width, data.d);
        EXPECT_GE(pack.end - pack.packed, CHUNK_ROWS * (width + step) * sizeof(uint16_t));
        EXPECT_EQ(pack.end, static_cast<uint64_t>(data.workspaceSize));
    }
}

TEST(TextGatedResidualGradTiling, A2UsesTheSameRecomputeThresholdAcrossWidths)
{
    constexpr int64_t minTasksForRecompute = 2;
    constexpr int64_t tokens = minTasksForRecompute * hcgrad::HC_GRAD_TASK_ROWS;
    constexpr int64_t narrow = hcgrad::HC_GRAD_PROJECTION_TILE_N;
    for (const uint64_t cubeCores : A2_CUBE_COUNTS_TO_TEST) {
        for (const auto width : {narrow, PROJECTION, hcgrad::HC_GRAD_MAX_PROJECTION}) {
            SCOPED_TRACE(width);
            TextGatedResidualGradTilingDataArch35 data{};
            ASSERT_TRUE(GetTiling(tokens, false, ge::DT_BF16, data, cubeCores, HIDDEN_ALIGNED, {CHANNELS, width}));
            EXPECT_TRUE(data.recomputeDirect);
            EXPECT_NE(data.weightPackOffset, 0U);
        }
    }
}

TEST(TextGatedResidualGradTiling, A2PackingRequiresBothOptionalInputs)
{
    constexpr int64_t width = hcgrad::HC_GRAD_MAX_PROJECTION;
    for (const auto shape : {Projection{CHANNELS, width, false, true}, Projection{CHANNELS, width, true, false},
                             Projection{CHANNELS, width, false, false}}) {
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(CHUNK_ROWS, false, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, HIDDEN_ALIGNED, shape));
        EXPECT_EQ(data.weightPackOffset, 0U);
        EXPECT_EQ(data.hasGate, shape.gate);
        EXPECT_EQ(data.hasGamma, shape.gamma);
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

TEST(TextGatedResidualGradTiling, A2SelectsPackingFromHiddenWidthAndUb)
{
    for (const int64_t hidden : {HIDDEN_WITH_VECTOR_TAIL, HIDDEN_ALIGNED, LAST_A2_PACKED_HIDDEN}) {
        SCOPED_TRACE(hidden);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(CHUNK_ROWS, false, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, hidden));
        ASSERT_NE(data.weightPackOffset, 0U);
        EXPECT_EQ(data.recomputeDirect != 0U, hidden <= HIDDEN);
        if (hidden == HIDDEN_ALIGNED) {
            EXPECT_EQ(data.vectorRowBlock, 1U);
        }
        EXPECT_LE(hcgrad::HcGradA2V1UbBytes(hidden, true), data.vectorUbBytes);
        const auto pack =
            hcgrad::BuildHcGradA2WeightNzLayout(data.weightPackOffset, CHUNK_ROWS, CHANNELS, PROJECTION, data.d);
        EXPECT_EQ(pack.end, static_cast<uint64_t>(data.workspaceSize));
    }
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(CHUNK_ROWS, false, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, FIRST_A2_UNPACKED_HIDDEN));
    EXPECT_GT(hcgrad::HcGradA2V1UbBytes(FIRST_A2_UNPACKED_HIDDEN, true), data.vectorUbBytes);
    EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
    EXPECT_EQ(data.weightPackOffset, 0U);
}

TEST(TextGatedResidualGradTiling, A2ShortBatchUsesOneAlignedChunk)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(SHORT_UNALIGNED_TOKENS, false, ge::DT_FLOAT16, data));
    EXPECT_EQ(data.taskCount, 1);
    EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
    EXPECT_EQ(data.fullBatchRows, hcgrad::HcGradAlign16(SHORT_UNALIGNED_TOKENS));
    EXPECT_FALSE(data.duplicateV1Operands);
    EXPECT_EQ(data.xnPanelRows, 0U);
    EXPECT_EQ(data.weightPackOffset, 0U);
    EXPECT_EQ(data.workspaceSlots, 1);
}

TEST(TextGatedResidualGradTiling, A2UsesAlignedChunksWithUnalignedTailRows)
{
    for (const uint64_t cubeCores : A2_CUBE_COUNTS_TO_TEST) {
        SCOPED_TRACE(cubeCores);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(CHUNK_ROWS + 1, false, ge::DT_BF16, data, cubeCores));
        EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
        EXPECT_EQ(data.fullBatchRows, data.taskRows);
        EXPECT_GT(data.taskCount, 1);
        EXPECT_TRUE(data.duplicateV1Operands);
        EXPECT_EQ(data.xnPanelRows, data.fullBatchRows);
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
}

TEST(TextGatedResidualGradTiling, A5ShortBatchUsesOneAlignedChunk)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(SHORT_UNALIGNED_TOKENS, true, ge::DT_BF16, data));
    EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
    EXPECT_EQ(data.fullBatchRows, hcgrad::HcGradAlign16(SHORT_UNALIGNED_TOKENS));
    EXPECT_FALSE(data.duplicateV1Operands);
    EXPECT_EQ(data.xnPanelRows, 0U);
    EXPECT_EQ(data.weightPackOffset, 0U);
    EXPECT_TRUE(data.panelG56);
    EXPECT_TRUE(data.preparedG56);
    EXPECT_TRUE(data.c1aToUb);
}

TEST(TextGatedResidualGradTiling, A5AlignedHiddenWidthUsesTheModelSchedule)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(CHUNK_ROWS, true, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, HIDDEN_ALIGNED));
    EXPECT_EQ(data.fullBatchRows, CHUNK_ROWS);
    EXPECT_TRUE(data.recomputeDirect);
    EXPECT_TRUE(data.panelG56);
    EXPECT_TRUE(data.preparedG56);
    EXPECT_TRUE(data.c1aToUb);
}

TEST(TextGatedResidualGradTiling, A5VectorTailUsesTheSameChunkSchedule)
{
    TextGatedResidualGradTilingDataArch35 data{};
    ASSERT_TRUE(GetTiling(CHUNK_ROWS, true, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, HIDDEN_WITH_VECTOR_TAIL));
    EXPECT_EQ(data.scheduleMode, hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE);
    EXPECT_EQ(data.fullBatchRows, data.taskRows);
    EXPECT_TRUE(data.duplicateV1Operands);
    EXPECT_TRUE(data.panelG56);
    EXPECT_TRUE(data.preparedG56);
    EXPECT_TRUE(data.c1aToUb);
}

TEST(TextGatedResidualGradTiling, A5StreamsEveryProjectionAndOptionalInputCombination)
{
    constexpr int64_t maxHidden = 4800;
    constexpr int64_t oddChannels = 3;
    constexpr int64_t oddTail = 17;
    constexpr int64_t narrow = hcgrad::HC_GRAD_VECTOR_ALIGN;
    constexpr int64_t wide = hcgrad::HC_GRAD_C1A_UB_TILE_N + narrow;
    const Projection shapes[] = {
        {1, narrow}, {oddChannels, wide}, {hcgrad::HC_GRAD_MAX_CHANNELS, hcgrad::HC_GRAD_MAX_PROJECTION}};
    for (auto shape : shapes) {
        for (bool gate : {false, true}) {
            for (bool gamma : {false, true}) {
                shape.gate = gate;
                shape.gamma = gamma;
                TextGatedResidualGradTilingDataArch35 data{};
                ASSERT_TRUE(
                    GetTiling(CHUNK_ROWS + oddTail, true, ge::DT_BF16, data, DEFAULT_A2_CUBE_CORES, maxHidden, shape));
                EXPECT_EQ(data.hasGate, gate);
                EXPECT_EQ(data.hasGamma, gamma);
                EXPECT_TRUE(data.panelG56);
                EXPECT_TRUE(data.preparedG56);
                EXPECT_TRUE(data.c1aToUb);
                EXPECT_LE(data.fullBatchRows, data.aicNum * hcgrad::HcGradA5C1aRows(shape.width));
            }
        }
    }
}

TEST(TextGatedResidualGradTiling, A5PairedRowsCoverOddTailsExactlyOnce)
{
    constexpr uint32_t cores = hcgrad::HC_GRAD_A5_TUNED_AIC_COUNT;
    constexpr uint32_t group = hcgrad::HC_GRAD_A5_ROW_GROUP;
    const uint32_t tokens[] = {1U,
                               group - 1U,
                               group,
                               group + 1U,
                               cores * group - 1U,
                               cores * group,
                               hcgrad::HC_GRAD_CHUNK_ROWS - 1U,
                               hcgrad::HC_GRAD_CHUNK_ROWS};
    for (const auto rows : tokens) {
        uint32_t next = 0U;
        for (uint32_t core = 0U; core < cores; ++core) {
            const auto range = hcgrad::ChunkC1aRange(rows, core, cores);
            EXPECT_EQ(range.start, next);
            EXPECT_LE(range.size, hcgrad::HC_GRAD_C1A_UB_TILE_M);
            for (uint32_t sub = 0U; sub < hcgrad::HC_GRAD_AIV_PER_AIC; ++sub) {
                const auto local = range.VectorRows(sub);
                EXPECT_EQ(local.start, next);
                next += local.size;
            }
            EXPECT_EQ(next, range.start + range.size);
        }
        EXPECT_EQ(next, rows);
    }
}

TEST(TextGatedResidualGradTiling, EmptyBatchHasNoChunks)
{
    for (bool a5 : {false, true}) {
        SCOPED_TRACE(a5);
        TextGatedResidualGradTilingDataArch35 data{};
        ASSERT_TRUE(GetTiling(0, a5, ge::DT_FLOAT16, data));
        EXPECT_EQ(data.fullBatchRows, 0);
        EXPECT_EQ(data.taskCount, 0);
        EXPECT_FALSE(data.c1aToUb);
        EXPECT_FALSE(data.preparedG56);
        EXPECT_FALSE(data.panelG56);
        EXPECT_EQ(data.workspaceSlots, 0);
        EXPECT_FALSE(data.duplicateV1Operands);
    }
}
} // namespace
