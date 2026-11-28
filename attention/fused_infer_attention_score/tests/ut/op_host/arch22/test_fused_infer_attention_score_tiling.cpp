/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>
#include "../fused_infer_attention_score_param.h"
#include "tiling_case_executor.h"

namespace FusedInferAttentionScoreUT {

class FusedInferAttentionScoreArch22TilingTest : public testing::TestWithParam<FusedInferAttentionTilingUtParam> {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

// 临时添加，待框架修复后删除
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FusedInferAttentionScoreArch22TilingTest);

TEST_P(FusedInferAttentionScoreArch22TilingTest, param)
{
    auto param = GetParam();
    struct EmptyCompileInfo {
    } compileInfo;
    const std::string A2SocInfo = "{\n"
                                  "  \"hardware_info\": {\n"
                                  "    \"BT_SIZE\": 0,\n"
                                  "    \"load3d_constraints\": \"1\",\n"
                                  "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                  "    \"Intrinsic_data_move_l12ub\": true,\n"
                                  "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                  "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                  "    \"UB_SIZE\": 196608,\n"
                                  "    \"L2_SIZE\": 201326592,\n"
                                  "    \"L1_SIZE\": 524288,\n"
                                  "    \"L0A_SIZE\": 65536,\n"
                                  "    \"L0B_SIZE\": 65536,\n"
                                  "    \"L0C_SIZE\": 131072,\n"
                                  "    \"vector_core_cnt\": 40,\n"
                                  "    \"cube_core_cnt\": 20,\n"
                                  "    \"socVersion\": \"Ascend910_B3\"\n"
                                  "  }\n"
                                  "}";

    if (!param.isTensorList) {
        gert::TilingContextPara tilingContextPara(
            "FusedInferAttentionScore",
            {param.query,
             param.key,
             param.value,
             param.pse_shift,
             param.atten_mask,
             param.actual_seq_lengths,
             param.actual_seq_lengths_kv,
             param.dequant_scale1,
             param.quant_scale1,
             param.dequant_scale2,
             param.quant_scale2,
             param.quant_offset2,
             param.antiquant_scale,
             param.antiquant_offset,
             param.block_table,
             param.query_padding_size,
             param.kv_padding_size,
             param.key_antiquant_scale,
             param.key_antiquant_offset,
             param.value_antiquant_scale,
             param.value_antiquant_offset,
             param.key_shared_prefix,
             param.value_shared_prefix,
             param.actual_shared_prefix_len,
             param.query_rope,
             param.key_rope,
             param.key_rope_antiquant_scale,
             param.dequant_scale_query,
             param.learnable_sink,
             param.q_start_idx,
             param.kv_start_idx},
            {param.attention_out, param.softmax_lse},
            {
                {"num_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.num_heads)},
                {"scale", Ops::Transformer::AnyValue::CreateFrom<float>(param.scale)},
                {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.pre_tokens)},
                {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.next_tokens)},
                {"input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.input_layout)},
                {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.num_key_value_heads)},
                {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.sparse_mode)},
                {"inner_precise", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.inner_precise)},
                {"block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.block_size)},
                {"antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.antiquant_mode)},
                {"softmax_lse_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(param.softmax_lse_flag)},
                {"key_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.key_antiquant_mode)},
                {"value_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.value_antiquant_mode)},
                {"query_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.query_quant_mode)},
                {"pse_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.pse_type)},
                {"out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.out_dtype)},
            },
            param.inputInstance, param.outputInstance, &compileInfo, "Ascend910B", 40, 196608, 4096, A2SocInfo);
        ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                        true);
        return;
    }

    std::vector<gert::TilingContextPara::TensorDescription> allInputs = {param.query,
                                                                         param.key,
                                                                         param.value,
                                                                         param.pse_shift,
                                                                         param.atten_mask,
                                                                         param.actual_seq_lengths,
                                                                         param.actual_seq_lengths_kv,
                                                                         param.dequant_scale1,
                                                                         param.quant_scale1,
                                                                         param.dequant_scale2,
                                                                         param.quant_scale2,
                                                                         param.quant_offset2,
                                                                         param.antiquant_scale,
                                                                         param.antiquant_offset,
                                                                         param.block_table,
                                                                         param.query_padding_size,
                                                                         param.kv_padding_size,
                                                                         param.key_antiquant_scale,
                                                                         param.key_antiquant_offset,
                                                                         param.value_antiquant_scale,
                                                                         param.value_antiquant_offset,
                                                                         param.key_shared_prefix,
                                                                         param.value_shared_prefix,
                                                                         param.actual_shared_prefix_len,
                                                                         param.query_rope,
                                                                         param.key_rope,
                                                                         param.key_rope_antiquant_scale,
                                                                         param.dequant_scale_query,
                                                                         param.learnable_sink,
                                                                         param.q_start_idx,
                                                                         param.kv_start_idx};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensors;
    std::vector<uint32_t> inputInstanceNum;
    inputTensors.emplace_back(allInputs[0]);
    inputInstanceNum.emplace_back(1);
    for (auto& t : param.keyList)
        inputTensors.emplace_back(t);
    inputInstanceNum.emplace_back(static_cast<uint32_t>(param.keyList.size()));
    for (auto& t : param.valueList)
        inputTensors.emplace_back(t);
    inputInstanceNum.emplace_back(static_cast<uint32_t>(param.valueList.size()));
    for (size_t i = 3; i < allInputs.size(); i++) {
        if (param.inputInstance[i] != 0) {
            inputTensors.emplace_back(allInputs[i]);
        }
        inputInstanceNum.emplace_back(param.inputInstance[i]);
    }
    std::vector<uint32_t> outputInstanceNum = param.outputInstance;

    gert::TilingContextPara tilingContextPara(
        "FusedInferAttentionScore", inputTensors, {param.attention_out, param.softmax_lse},
        {
            {"num_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.num_heads)},
            {"scale", Ops::Transformer::AnyValue::CreateFrom<float>(param.scale)},
            {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.pre_tokens)},
            {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.next_tokens)},
            {"input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.input_layout)},
            {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.num_key_value_heads)},
            {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.sparse_mode)},
            {"inner_precise", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.inner_precise)},
            {"block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.block_size)},
            {"antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.antiquant_mode)},
            {"softmax_lse_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(param.softmax_lse_flag)},
            {"key_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.key_antiquant_mode)},
            {"value_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.value_antiquant_mode)},
            {"query_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.query_quant_mode)},
            {"pse_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.pse_type)},
            {"out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.out_dtype)},
        },
        inputInstanceNum, outputInstanceNum, &compileInfo, "Ascend910B", 40, 196608, 4096, A2SocInfo);

    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);
}

INSTANTIATE_TEST_SUITE_P(
    FusedInferAttentionScore, FusedInferAttentionScoreArch22TilingTest,
    testing::ValuesIn(GetCasesFromCsv<FusedInferAttentionTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<FusedInferAttentionTilingUtParam>);

namespace {

constexpr uint64_t TILING_KEY_PREFIX_DIVISOR = 1000000000000000ULL;
constexpr uint64_t GQA_HIGH_PERF_PREFIX = 103ULL;
constexpr uint64_t MLA_HIGH_PERF_PREFIX = 105ULL;

struct EmptyCompileInfo {};
EmptyCompileInfo g_actualSeqCompileInfo;

class FusedInferAttentionScoreActualSeqLenBroadcastTest : public testing::Test {};

gert::TilingContextPara BuildActualSeqLenContext(const gert::TilingContextPara::TensorDescription& queryDesc,
                                                 const gert::TilingContextPara::TensorDescription& kvDesc,
                                                 const gert::TilingContextPara::TensorDescription& actualSeqQDesc,
                                                 const gert::TilingContextPara::TensorDescription& actualSeqKvDesc,
                                                 const gert::TilingContextPara::TensorDescription& queryRopeDesc,
                                                 const gert::TilingContextPara::TensorDescription& keyRopeDesc,
                                                 int64_t numHeads, int64_t numKvHeads)
{
    static const std::string socInfo = "{\n"
                                       "  \"hardware_info\": {\n"
                                       "    \"BT_SIZE\": 0,\n"
                                       "    \"load3d_constraints\": \"1\",\n"
                                       "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                       "    \"Intrinsic_data_move_l12ub\": true,\n"
                                       "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                       "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                       "    \"UB_SIZE\": 196608,\n"
                                       "    \"L2_SIZE\": 201326592,\n"
                                       "    \"L1_SIZE\": 524288,\n"
                                       "    \"L0A_SIZE\": 65536,\n"
                                       "    \"L0B_SIZE\": 65536,\n"
                                       "    \"L0C_SIZE\": 131072,\n"
                                       "    \"vector_core_cnt\": 40,\n"
                                       "    \"cube_core_cnt\": 20,\n"
                                       "    \"socVersion\": \"Ascend910_B3\"\n"
                                       "  }\n"
                                       "}";
    return gert::TilingContextPara(
        "FusedInferAttentionScore",
        {
            queryDesc,     kvDesc,      kvDesc,     TD_DEFAULT, TD_DEFAULT, actualSeqQDesc, actualSeqKvDesc, TD_DEFAULT,
            TD_DEFAULT,    TD_DEFAULT,  TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT,     TD_DEFAULT,      TD_DEFAULT,
            TD_DEFAULT,    TD_DEFAULT,  TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT,     TD_DEFAULT,      TD_DEFAULT,
            queryRopeDesc, keyRopeDesc, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT,     TD_DEFAULT,
        },
        {
            queryDesc,
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"num_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(numHeads)},
            {"scale", Ops::Transformer::AnyValue::CreateFrom<float>(0.041666666666666f)},
            {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2147483647)},
            {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2147483647)},
            {"input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSH")},
            {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(numKvHeads)},
            {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"inner_precise", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"softmax_lse_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"key_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"value_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"query_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"pse_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        },
        &g_actualSeqCompileInfo, "Ascend910B", 40, 196608, 4096, socInfo);
}

} // namespace

TEST_F(FusedInferAttentionScoreActualSeqLenBroadcastTest, NonQuantBroadcastSingleActualSeqLenBatchGtOne)
{
    int64_t actualSeqQ[] = {8};
    int64_t actualSeqKv[] = {512};
    auto ctx = BuildActualSeqLenContext({{{4, 13, 2048}, {4, 13, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{4, 1024, 128}, {4, 1024, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqQ},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqKv}, TD_DEFAULT,
                                        TD_DEFAULT, 16, 1);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(ctx, tilingInfo));
    EXPECT_EQ(static_cast<uint64_t>(tilingInfo.tilingKey) / TILING_KEY_PREFIX_DIVISOR, GQA_HIGH_PERF_PREFIX);
}

TEST_F(FusedInferAttentionScoreActualSeqLenBroadcastTest, NonQuantMlaBroadcastSingleActualSeqLenBatchGtOne)
{
    int64_t actualSeqQ[] = {1};
    int64_t actualSeqKv[] = {2048};
    auto ctx = BuildActualSeqLenContext({{{4, 2, 512}, {4, 2, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{4, 4096, 512}, {4, 4096, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqQ},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqKv},
                                        {{{4, 2, 64}, {4, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{4, 4096, 64}, {4, 4096, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, 1, 1);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(ctx, tilingInfo));
    EXPECT_EQ(static_cast<uint64_t>(tilingInfo.tilingKey) / TILING_KEY_PREFIX_DIVISOR, MLA_HIGH_PERF_PREFIX);
}

TEST_F(FusedInferAttentionScoreActualSeqLenBroadcastTest, NonQuantAndMlaRuntimeNullActualSeqLenData)
{
    auto gqaCtx = BuildActualSeqLenContext({{{4, 13, 2048}, {4, 13, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4, 1024, 128}, {4, 1024, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                           {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr}, TD_DEFAULT,
                                           TD_DEFAULT, 16, 1);
    TilingInfo gqaTilingInfo;
    EXPECT_TRUE(ExecuteTiling(gqaCtx, gqaTilingInfo));
    EXPECT_EQ(static_cast<uint64_t>(gqaTilingInfo.tilingKey) / TILING_KEY_PREFIX_DIVISOR, GQA_HIGH_PERF_PREFIX);

    auto mlaCtx = BuildActualSeqLenContext({{{4, 2, 512}, {4, 2, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4, 4096, 512}, {4, 4096, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                           {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                           {{{4, 2, 64}, {4, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4, 4096, 64}, {4, 4096, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}, 1, 1);
    TilingInfo mlaTilingInfo;
    EXPECT_TRUE(ExecuteTiling(mlaCtx, mlaTilingInfo));
    EXPECT_EQ(static_cast<uint64_t>(mlaTilingInfo.tilingKey) / TILING_KEY_PREFIX_DIVISOR, MLA_HIGH_PERF_PREFIX);
}

TEST_F(FusedInferAttentionScoreActualSeqLenBroadcastTest, NonQuantRejectsInvalidActualSeqLenSizeBetweenOneAndBatch)
{
    int64_t invalidSeq[] = {8, 8};
    int64_t validKv[] = {512};
    auto invalidQCtx = BuildActualSeqLenContext({{{4, 13, 2048}, {4, 13, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                {{{4, 1024, 128}, {4, 1024, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, invalidSeq},
                                                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, validKv}, TD_DEFAULT,
                                                TD_DEFAULT, 16, 1);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(invalidQCtx, tilingInfo));

    int64_t validQ[] = {8};
    auto invalidKvCtx = BuildActualSeqLenContext({{{4, 13, 2048}, {4, 13, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                 {{{4, 1024, 128}, {4, 1024, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                 {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, validQ},
                                                 {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, invalidSeq},
                                                 TD_DEFAULT, TD_DEFAULT, 16, 1);
    EXPECT_FALSE(ExecuteTiling(invalidKvCtx, tilingInfo));
}

} // namespace FusedInferAttentionScoreUT
