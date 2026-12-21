/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../fused_infer_attention_score_param.h"
#include "../../../../op_host/fused_infer_attention_score_tiling_compile_info.h"
#include "tiling_case_executor.h"

namespace FusedInferAttentionScoreUT {

class FusedInferAttentionScoreArch35TilingTest : public testing::TestWithParam<FusedInferAttentionTilingUtParam> {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FusedInferAttentionScoreArch35TilingTest);

TEST_P(FusedInferAttentionScoreArch35TilingTest, param)
{
    auto param = GetParam();
    optiling::FusedInferAttentionScoreCompileInfo compileInfo = {};

    const std::string A5SocInfo = "{\n"
                                  "  \"hardware_info\": {\n"
                                  "    \"BT_SIZE\": 0,\n"
                                  "    \"load3d_constraints\": \"1\",\n"
                                  "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                  "    \"Intrinsic_data_move_l12ub\": true,\n"
                                  "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                  "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                  "    \"UB_SIZE\": 196608,\n"
                                  "    \"L2_SIZE\": 117440512,\n"
                                  "    \"L1_SIZE\": 524288,\n"
                                  "    \"L0A_SIZE\": 65536,\n"
                                  "    \"L0B_SIZE\": 65536,\n"
                                  "    \"L0C_SIZE\": 65536,\n"
                                  "    \"vector_core_cnt\": 64,\n"
                                  "    \"cube_core_cnt\": 32,\n"
                                  "    \"socVersion\": \"Ascend950\"\n"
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
            &compileInfo, "Ascend950", 64, 196608, 16384, A5SocInfo);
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
        inputInstanceNum, outputInstanceNum, &compileInfo, "Ascend950", 64, 196608, 16384, A5SocInfo);

    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);
}

INSTANTIATE_TEST_SUITE_P(
    FusedInferAttentionScore, FusedInferAttentionScoreArch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<FusedInferAttentionTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<FusedInferAttentionTilingUtParam>);

class FusedInferAttentionScoreArch35ManualTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    const std::string A5SocInfo = "{\n"
                                  "  \"hardware_info\": {\n"
                                  "    \"BT_SIZE\": 0,\n"
                                  "    \"load3d_constraints\": \"1\",\n"
                                  "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                  "    \"Intrinsic_data_move_l12ub\": true,\n"
                                  "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                  "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                  "    \"UB_SIZE\": 196608,\n"
                                  "    \"L2_SIZE\": 117440512,\n"
                                  "    \"L1_SIZE\": 524288,\n"
                                  "    \"L0A_SIZE\": 65536,\n"
                                  "    \"L0B_SIZE\": 65536,\n"
                                  "    \"L0C_SIZE\": 65536,\n"
                                  "    \"vector_core_cnt\": 64,\n"
                                  "    \"cube_core_cnt\": 32,\n"
                                  "    \"socVersion\": \"Ascend950\"\n"
                                  "  }\n"
                                  "}";

    using TD = gert::TilingContextPara::TensorDescription;
    optiling::FusedInferAttentionScoreCompileInfo tilingCompileInfo = {};

    gert::TilingContextPara MakeContext(const std::string& layout, int64_t blockSize, int64_t kvHeads, int64_t qHeads,
                                        int64_t sparseMode)
    {
        using Ops::Transformer::AnyValue;
        const bool tnd = layout == "TND";
        const TD unused(gert::StorageShape(), ge::DT_FLOAT16, ge::FORMAT_ND);
        return gert::TilingContextPara("FusedInferAttentionScore", std::vector<TD>(31, unused), {unused, unused},
                                       {
                                           {"num_heads", AnyValue::CreateFrom<int64_t>(qHeads)},
                                           {"scale", AnyValue::CreateFrom<float>(1.0f)},
                                           {"pre_tokens", AnyValue::CreateFrom<int64_t>(2147483647)},
                                           {"next_tokens", AnyValue::CreateFrom<int64_t>(2147483647)},
                                           {"input_layout", AnyValue::CreateFrom<std::string>(layout)},
                                           {"num_key_value_heads", AnyValue::CreateFrom<int64_t>(kvHeads)},
                                           {"sparse_mode", AnyValue::CreateFrom<int64_t>(sparseMode)},
                                           {"inner_precise", AnyValue::CreateFrom<int64_t>(0)},
                                           {"block_size", AnyValue::CreateFrom<int64_t>(blockSize)},
                                           {"antiquant_mode", AnyValue::CreateFrom<int64_t>(0)},
                                           {"softmax_lse_flag", AnyValue::CreateFrom<bool>(tnd)},
                                           {"key_antiquant_mode", AnyValue::CreateFrom<int64_t>(0)},
                                           {"value_antiquant_mode", AnyValue::CreateFrom<int64_t>(0)},
                                           {"query_quant_mode", AnyValue::CreateFrom<int64_t>(0)},
                                           {"pse_type", AnyValue::CreateFrom<int64_t>(0)},
                                           {"out_dtype", AnyValue::CreateFrom<int64_t>(0)},
                                       },
                                       &tilingCompileInfo, "Ascend950", 64, 196608, 16384, A5SocInfo);
    }

    gert::TilingContextPara MakePaContext(const std::string& layout, int64_t blockSize, int64_t kvHeads,
                                          int64_t qHeads = 32)
    {
        return MakeContext(layout, blockSize, kvHeads, qHeads, layout == "TND" ? 0 : 1);
    }

    void CheckSingleTokenPseWorkspace(int64_t qHeads, int64_t kvHeads, int64_t headDim, int64_t kvLen)
    {
        constexpr int64_t blockSize = 128;
        const int64_t blocks = (kvLen + blockSize - 1) / blockSize;
        const int64_t hidden = kvHeads * headDim;
        auto ctx = MakePaContext("BNSD", blockSize, kvHeads, qHeads);
        auto& in = ctx.inputTensorDesc_;
        in[0] = TD({{1, qHeads, 1, headDim}, {1, qHeads, 1, headDim}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[1] = in[2] = TD({{blocks, blockSize, hidden}, {blocks, blockSize, hidden}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[3] = TD({{1, qHeads, 1, kvLen}, {1, qHeads, 1, kvLen}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[4] = TD({{1, 1, kvLen}, {1, 1, kvLen}}, ge::DT_BOOL, ge::FORMAT_ND);
        in[5] = in[6] = TD({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND);
        in[14] = TD({{1, blocks + 1}, {1, blocks + 1}}, ge::DT_INT32, ge::FORMAT_ND);
        ctx.outputTensorDesc_[0] = in[0];

        TilingInfo estimate, actual;
        ASSERT_TRUE(ExecuteTiling(ctx, estimate));
        int64_t q[] = {1};
        int64_t kv[] = {kvLen};
        in[5] = TD({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, q);
        in[6] = TD({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, kv);
        ASSERT_TRUE(ExecuteTiling(ctx, actual));
        ASSERT_EQ(estimate.workspaceSizes.size(), 1U);
        ASSERT_EQ(actual.workspaceSizes.size(), 1U);
        EXPECT_GE(estimate.workspaceSizes[0], actual.workspaceSizes[0]);
    }
};

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, tnd_pa_sink_covers_runtime_workspace)
{
    for (int64_t kvHeads : {4, 1}) {
        auto ctx = MakePaContext("TND", 336, kvHeads);
        auto& in = ctx.inputTensorDesc_;
        const int64_t hidden = 238 * kvHeads;
        in[0] = TD({{4, 32, 238}, {4, 32, 238}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[1] = in[2] = TD({{74, 336, hidden}, {74, 336, hidden}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[5] = in[6] = TD({{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND);
        in[14] = TD({{7, 14}, {7, 14}}, ge::DT_INT32, ge::FORMAT_ND);
        ctx.outputTensorDesc_[0] = in[0];
        ctx.outputTensorDesc_[1] = TD({{4, 32, 1}, {4, 32, 1}}, ge::DT_FLOAT, ge::FORMAT_ND);

        TilingInfo estimate, actual;
        ASSERT_TRUE(ExecuteTiling(ctx, estimate));
        int64_t q[] = {1, 2, 2, 2, 3, 4, 4};
        int64_t kv[] = {4608, 3120, 3120, 3120, 3120, 3120, 3120};
        in[6] = TD({{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND, true, kv);
        TilingInfo unknownQ;
        ASSERT_TRUE(ExecuteTiling(ctx, unknownQ));
        in[5] = TD({{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND, true, q);
        ASSERT_TRUE(ExecuteTiling(ctx, actual));
        ASSERT_EQ(estimate.workspaceSizes.size(), 1U);
        ASSERT_EQ(unknownQ.workspaceSizes.size(), 1U);
        ASSERT_EQ(actual.workspaceSizes.size(), 1U);
        EXPECT_GE(estimate.workspaceSizes[0], actual.workspaceSizes[0]);
        EXPECT_GE(unknownQ.workspaceSizes[0], actual.workspaceSizes[0]);

        q[0] = 2; // S1 = 2 时，336 在下沉预估时通过，实际 tiling 时被拦截。
        TilingInfo invalid, unknownKv;
        EXPECT_FALSE(ExecuteTiling(ctx, invalid));
        in[6] = TD({{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND);
        EXPECT_TRUE(ExecuteTiling(ctx, unknownKv));
    }
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, tnd_pa_sink_checks_block_size_union)
{
    for (int64_t blockSize : {335, 336, 528, 640}) {
        // T > B 时仍允许单 token 规格的 336，T = 1 时仍允许多 token 规格的 640。
        const int64_t tokens = blockSize == 640 ? 1 : 8;
        auto ctx = MakePaContext("TND", blockSize, 4);
        auto& in = ctx.inputTensorDesc_;
        in[0] = TD({{tokens, 32, 238}, {tokens, 32, 238}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[1] = in[2] = TD({{74, blockSize, 952}, {74, blockSize, 952}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[5] = in[6] = TD({{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND);
        in[14] = TD({{7, 14}, {7, 14}}, ge::DT_INT32, ge::FORMAT_ND);
        ctx.outputTensorDesc_[0] = in[0];
        ctx.outputTensorDesc_[1] = TD({{tokens, 32, 1}, {tokens, 32, 1}}, ge::DT_FLOAT, ge::FORMAT_ND);
        TilingInfo estimate;
        EXPECT_EQ(ExecuteTiling(ctx, estimate), blockSize == 336 || blockSize == 640) << "blockSize=" << blockSize;
    }
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, ascend960dt_no_quant_bnsd_different_qk_v_dims)
{
    auto ctx = MakeContext("BNSD", 0, 4, 16, 0);
    ctx.socVersion_ = "Ascend960DT";
    ctx.coreNum_ = 32;
    ctx.ubSize_ = 262144;
    ctx.socInfoString_ = R"({
        "hardware_info": {
            "socVersion": "Ascend960DT", "CORE_NUM": 32, "vector_core_cnt": 32, "cube_core_cnt": 32,
            "UB_SIZE": 262144, "L2_SIZE": 134217728, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144
        }
    })";
    auto& inputs = ctx.inputTensorDesc_;
    inputs[0] = TD({{1, 16, 16, 128}, {1, 16, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    inputs[1] = TD({{1, 4, 512, 128}, {1, 4, 512, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    inputs[2] = TD({{1, 4, 512, 64}, {1, 4, 512, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    ctx.outputTensorDesc_[0] = TD({{1, 16, 16, 64}, {1, 16, 16, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND);

    constexpr uint64_t expectedTilingKey64x128 = 132391680ULL;
    ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, expectedTilingKey64x128);
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, pa_pse_single_token_sink_covers_flash_decode)
{
    CheckSingleTokenPseWorkspace(32, 4, 128, 4096);
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, pa_pse_large_g_sink_covers_flash_decode)
{
    // G = 128，长 KV 使 SplitS2 用满每核 64 行归约空间。
    CheckSingleTokenPseWorkspace(128, 1, 256, 16384);
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, pa_pse_defers_s2_check_until_runtime)
{
    auto ctx = MakePaContext("BNSD", 128, 32);
    auto& in = ctx.inputTensorDesc_;
    in[0] = TD({{4, 32, 500, 128}, {4, 32, 500, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    in[1] = in[2] = TD({{4, 128, 4096}, {4, 128, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    in[3] = TD({{4, 32, 500, 500}, {4, 32, 500, 500}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    in[4] = TD({{1, 500, 500}, {1, 500, 500}}, ge::DT_BOOL, ge::FORMAT_ND);
    in[5] = in[6] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND);
    in[14] = TD({{4, 4}, {4, 4}}, ge::DT_INT32, ge::FORMAT_ND);
    ctx.outputTensorDesc_[0] = in[0];

    TilingInfo estimate, actual, invalid;
    ASSERT_TRUE(ExecuteTiling(ctx, estimate));
    in[3] = TD({{1, 500, 500}, {1, 500, 500}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    EXPECT_FALSE(ExecuteTiling(ctx, invalid));
    in[3] = TD({{4, 32, 499, 500}, {4, 32, 499, 500}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    EXPECT_FALSE(ExecuteTiling(ctx, invalid));
    in[3] = TD({{4, 32, 500, 500}, {4, 32, 500, 500}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    int64_t kv[] = {64, 64, 128, 64};
    in[6] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, kv);
    int64_t q[] = {10, 128, 256, 500};
    in[5] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, q);
    ASSERT_TRUE(ExecuteTiling(ctx, actual));
    in[5] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND);
    in[3] = TD({{1, 32, 1, 127}, {1, 32, 1, 127}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    TilingInfo sinkBroadcast;
    EXPECT_TRUE(ExecuteTiling(ctx, sinkBroadcast));
    in[5] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, q);
    EXPECT_FALSE(ExecuteTiling(ctx, invalid));
    in[3] = TD({{1, 32, 1, 128}, {1, 32, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    TilingInfo broadcast;
    EXPECT_TRUE(ExecuteTiling(ctx, broadcast));

    // 下沉预估跳过 S2 校验。实际 tiling 时 129 个 KV token 占两页，PSE 末维至少为 256。
    in[1] = in[2] = TD({{5, 128, 4096}, {5, 128, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    kv[2] = 129;
    for (int64_t width : {129, 255, 256}) {
        in[3] = TD({{1, 32, 1, width}, {1, 32, 1, width}}, ge::DT_FLOAT16, ge::FORMAT_ND);
        in[5] = in[6] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND);
        TilingInfo sink, runtime;
        EXPECT_TRUE(ExecuteTiling(ctx, sink)) << "width=" << width;
        in[5] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, q);
        in[6] = TD({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, kv);
        EXPECT_EQ(ExecuteTiling(ctx, runtime), width == 256) << "width=" << width;
    }
}

TEST_F(FusedInferAttentionScoreArch35ManualTilingTest, tensorlist_kv_batch_not_1_failed)
{
    optiling::FusedInferAttentionScoreCompileInfo compileInfo = {};

    gert::StorageShape queryShape({4, 16, 1024, 128}, {4, 16, 1024, 128});
    gert::StorageShape kvShapeBad({2, 2, 1024, 128}, {2, 2, 1024, 128});
    gert::StorageShape kvShapeGood({1, 2, 512, 128}, {1, 2, 512, 128});

    std::vector<gert::TilingContextPara::TensorDescription> inputTensors;
    std::vector<uint32_t> inputInstanceNum;
    inputTensors.emplace_back(queryShape, ge::DT_BF16, ge::FORMAT_ND);
    inputInstanceNum.emplace_back(1);
    for (int i = 0; i < 4; i++) {
        const gert::StorageShape& kvShape = (i == 0) ? kvShapeBad : kvShapeGood;
        inputTensors.emplace_back(kvShape, ge::DT_BF16, ge::FORMAT_ND);
    }
    inputInstanceNum.emplace_back(4);
    for (int i = 0; i < 4; i++) {
        const gert::StorageShape& kvShape = (i == 0) ? kvShapeBad : kvShapeGood;
        inputTensors.emplace_back(kvShape, ge::DT_BF16, ge::FORMAT_ND);
    }
    inputInstanceNum.emplace_back(4);
    for (size_t i = 3; i < 31; i++) {
        inputInstanceNum.emplace_back(0);
    }

    gert::TilingContextPara tilingContextPara(
        "FusedInferAttentionScore", inputTensors, {{queryShape, ge::DT_BF16, ge::FORMAT_ND}},
        {
            {"num_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"scale", Ops::Transformer::AnyValue::CreateFrom<float>(0.08838834764831843f)},
            {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(65535)},
            {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
            {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"inner_precise", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
            {"antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"softmax_lse_flag", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"key_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"value_antiquant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"query_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"pse_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        },
        inputInstanceNum, {1, 0}, &compileInfo, "Ascend950", 64, 196608, 16384, A5SocInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

} // namespace FusedInferAttentionScoreUT
