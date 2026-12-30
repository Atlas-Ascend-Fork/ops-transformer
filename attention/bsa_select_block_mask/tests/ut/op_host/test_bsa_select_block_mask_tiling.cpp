/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include <string>

#include "../../../op_host/bsa_select_block_mask_tiling_base.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class BSASelectBlockMaskTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "--- BSASelectBlockMaskTiling UT SetUp ---" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "--- BSASelectBlockMaskTiling UT TearDown ---" << std::endl;
    }
};

// ============================================================================
// 测试用例 1: BNSD Layout 基本场景
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_bnsd_case0)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 1, n = 4, s = 256, s_kv = 256, d = 128;
    int64_t blockX = 128, blockY = 128;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[1] = {s};
    int64_t actualSeqKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// --- Input Info ---
         // 0: query [B, N, S, D]
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [B, N, S_kv, D]
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape (OPTIONAL, has value)
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths (OPTIONAL, has value)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv (OPTIONAL, has value)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 7: actual_block_len_key (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// --- Output Info ---
         // 0: block_sparse_mask_out [B, N, ceilQ, ceilKv]
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {// --- Attr Info (对齐 OpDef 里的 5 个属性顺序) ---
         {"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    uint64_t expectTilingKey = 17UL;

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ============================================================================
// 测试用例 2: 不同 block shape (64x64)
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_bnsd_block64)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 1, n = 2, s = 512, s_kv = 512, d = 128;
    int64_t blockX = 64, blockY = 64;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[1] = {s};
    int64_t actualSeqKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 7: actual_block_len_key
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// 0: block_sparse_mask_out
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.25f)}},
        &compileInfo);

    uint64_t expectTilingKey = 17UL;

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ============================================================================
// 测试用例 3: BF16 数据类型
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_bf16_case)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 1, n = 1, s = 256, s_kv = 256, d = 128;
    int64_t blockX = 128, blockY = 128;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[1] = {s};
    int64_t actualSeqKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query (BF16)
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_BF16, ge::FORMAT_ND},
         // 1: key (BF16)
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_BF16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 7: actual_block_len_key
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// 0: block_sparse_mask_out
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    uint64_t expectTilingKey = 17UL;

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ============================================================================
// 测试用例 4: batch > 1 场景
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_batch2_case)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 2, n = 2, s = 256, s_kv = 256, d = 128;
    int64_t blockX = 128, blockY = 128;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[2] = {s, s};
    int64_t actualSeqKvData[2] = {s_kv, s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 7: actual_block_len_key
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// 0: block_sparse_mask_out
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.75f)}},
        &compileInfo);

    uint64_t expectTilingKey = 17UL;

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ============================================================================
// 测试用例 5: TND Layout 一致场景（Q/KV 均为 TND）
// tilingKey 编码: LAYOUT_Q 占低 4 位, LAYOUT_KV 占高 4 位（TND=0, BNSD=1）
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_tnd_case)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    // TND: query [totalQ, N, D], key [totalKv, N, D]；batch/maxSeqLen 由 lens 常量推导
    int64_t totalQ = 1624, totalKv = 3584, n = 8, d = 128;
    int64_t blockX = 256, blockY = 256;
    int64_t maxQ = 1024, maxKv = 2048; // max(600, 1024) / max(2048, 1536)
    int64_t ceilQ = (maxQ + blockX - 1) / blockX;
    int64_t ceilKv = (maxKv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[2] = {600, 1024};
    int64_t actualSeqKvData[2] = {2048, 1536};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// --- Input Info ---
         // 0: query [totalQ, N, D]
         {{{totalQ, n, d}, {totalQ, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [totalKv, N, D]
         {{{totalKv, n, d}, {totalKv, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape (OPTIONAL, has value)
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths (OPTIONAL, has value)
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv (OPTIONAL, has value)
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 7: actual_block_len_key (OPTIONAL, not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// --- Output Info ---
         // 0: block_sparse_mask_out [B, N, ceilQ, ceilKv]
         {{{2, n, ceilQ, ceilKv}, {2, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {// --- Attr Info (对齐 OpDef 里的 5 个属性顺序) ---
         {"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    // Q/KV 均为 TND: LAYOUT_Q=0(低 4 位), LAYOUT_KV=0(高 4 位) -> tilingKey=0
    uint64_t expectTilingKey = 0UL;

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey);
}

// ============================================================================
// 负向用例: 非法 sparsity 应向上层传播失败
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, tiling_invalid_sparsity)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 1, n = 4, s = 256, s_kv = 256, d = 128;
    int64_t blockX = 128, blockY = 128;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t actualSeqData[1] = {s};
    int64_t actualSeqKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query [B, N, S, D]
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [B, N, S_kv, D]
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6-7: actual block lengths (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.0f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 负向用例: BNSD 下 actual_seq_lengths 超 S 维应拒绝
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_actual_seq_exceeds_s_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t b = 1, n = 4, s = 256, s_kv = 256, d = 128;
    int64_t blockX = 128, blockY = 128;
    int64_t ceilQ = (s + blockX - 1) / blockX;
    int64_t ceilKv = (s_kv + blockY - 1) / blockY;

    int64_t blockShapeData[2] = {blockX, blockY};
    int64_t badSeqData[1] = {2048}; // > S(256)
    int64_t actualSeqKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query [B, N, S, D]
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [B, N, S_kv, D]
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths (超界: 2048 > S=256)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)badSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6-7: actual block lengths (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 负向用例: TND 下缺 actual_seq_lengths_kv 应拒绝
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_tnd_missing_actual_seq_kv)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t totalQ = 512, totalKv = 512, b = 2, n = 2, d = 128;
    int64_t blockShapeData[2] = {128, 128};
    int64_t actualSeqData[2] = {256, 256};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query [T, N, D]
         {{{totalQ, n, d}, {totalQ, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [T, N, D]
         {{{totalKv, n, d}, {totalKv, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv (TND 下缺失, 应拒绝)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 6-7: actual block lengths (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, 2, 2}, {b, n, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 负向用例: key 的 N 与 query 的 N 不一致应拒绝 (TND 布局)
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_key_n_mismatch_tnd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    int64_t totalQ = 512, totalKv = 512, b = 2, n = 2, kvN = 4, d = 128;
    int64_t blockShapeData[2] = {128, 128};
    int64_t actualSeqData[2] = {256, 256};
    int64_t actualSeqKvData[2] = {256, 256};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query [T, N, D]
         {{{totalQ, n, d}, {totalQ, n, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [T, kvN, D] (N != query N, 应拒绝)
         {{{totalKv, kvN, d}, {totalKv, kvN, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6-7: actual block lengths (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, 2, 2}, {b, n, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 负向用例: 出参总容量小于内部网格写出量应拒绝
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_mask_size_smaller_than_grid_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    // 内部网格 4x4(B=1,N=2 -> 需 32 元素), 声明 [1,2,3,3]=18 偏小应拒绝
    int64_t b = 1, n = 2, s = 512, s_kv = 512, d = 128;
    int64_t blockShapeData[2] = {128, 128};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4-7: seq lens / block lens (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out: 3x3 偏小, 内部需 4x4
         {{{b, n, 3, 3}, {b, n, 3, 3}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 正向用例: 出参总容量足够(偏大/维度重排)应放行
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, allows_mask_size_oversized_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    // 内部网格 4x4(B=1,N=2 -> 需 32 元素), 声明 [1,2,5,5]=50 偏大应放行
    int64_t b = 1, n = 2, s = 512, s_kv = 512, d = 128;
    int64_t blockShapeData[2] = {128, 128};
    int64_t seqLensData[1] = {s};
    int64_t seqLensKvData[1] = {s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4-5: seq lens (provided)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)seqLensData},
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)seqLensKvData},
         // 6-7: block lens (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out: 5x5 偏大, 总量足够应放行
         {{{b, n, 5, 5}, {b, n, 5, 5}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 17UL);
}

// ============================================================================
// 负向用例: BNSD 下 B=2 但 actual_seq_lengths 只传 1 项应拒绝
// (kernel 按 batchIdx<batchSize 读长度表, 元素数不足会读越界)
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_short_seq_lens_table_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    // Q/K 均为 [2,2,256,128]; Q 长度表只传 [256](1 项, 取值在范围内), KV 侧 [256,256]
    int64_t b = 2, n = 2, s = 256, s_kv = 256, d = 128;
    int64_t blockShapeData[2] = {128, 128};

    int64_t shortSeqData[1] = {s};
    int64_t actualSeqKvData[2] = {s_kv, s_kv};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query [B, N, S, D]
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key [B, N, S_kv, D]
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths (元素数 1 != batchSize 2)
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)shortSeqData},
         // 5: actual_seq_lengths_kv (合法: 2 项)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6-7: actual block lengths (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, 2, 2}, {b, n, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// 正向用例: actual_block_len 元素数偏大(模型侧按上界预分配)应放行
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, allows_block_len_oversized_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;

    // 内部网格: B=2, xBlocks=ceil(256/128)=2 -> required=4; 声明 6 个元素(尾部冗余)应放行
    int64_t b = 2, n = 2, s = 256, s_kv = 256, d = 128;
    int64_t blockShapeData[2] = {128, 128};
    int64_t seqLensData[2] = {s, s};
    int64_t seqLensKvData[2] = {s_kv, s_kv};
    int64_t oversizedBlockLen[6] = {128, 128, 128, 128, 128, 128};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape (not provided)
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4-5: seq lens (provided)
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)seqLensData},
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)seqLensKvData},
         // 6-7: block lens (provided, 6 elements > required 4)
         {{{6}, {6}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)oversizedBlockLen},
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// block_sparse_mask_out
         {{{b, n, 2, 2}, {b, n, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 17UL);
}

// ============================================================================
// 负向用例: actual_block_len_query 元素数不足应拒绝
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, rejects_short_actual_block_len_query_bnsd)
{
    optiling::BSASelectBlockMaskCompileInfo compileInfo;
    int64_t b = 2, n = 2, s = 256, s_kv = 256, d = 128;
    int64_t blockShapeData[2] = {128, 128};
    int64_t actualSeqData[2] = {s, s};
    int64_t actualSeqKvData[2] = {s_kv, s_kv};
    int64_t shortActualBlockLen[1] = {128};

    gert::TilingContextPara tilingContextPara(
        "BSASelectBlockMask",
        {// 0: query
         {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 1: key
         {{{b, n, s_kv, d}, {b, n, s_kv, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         // 2: block_shape
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
         // 3: post_block_shape
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
         // 4: actual_seq_lengths
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
         // 5: actual_seq_lengths_kv
         {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqKvData},
         // 6: actual_block_len_query (不足: 需要 B * Xblocks = 4)
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)shortActualBlockLen},
         // 7: actual_block_len_key
         {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
        {// 0: block_sparse_mask_out
         {{{b, n, 2, 2}, {b, n, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND}},
        {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
         {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
         {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
         {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// workspace 布局一致性: host 计算的 totalWorkspaceSize 必须覆盖 kernel 侧
// (postStagingOffset/softmaxTmpOffset 无条件 512 对齐) 的布局末端，
// 否则 topk 区域越界 (issue #9253)。
// ============================================================================
TEST_F(BSASelectBlockMaskTilingTest, workspace_covers_kernel_aligned_layout)
{
    for (int64_t s : {384L, 640L, 768L, 896L, 1152L, 2048L}) {
        optiling::BSASelectBlockMaskCompileInfo compileInfo;
        int64_t b = 1, n = 1, d = 128;
        int64_t blockX = 128, blockY = 128;
        int64_t ceilQ = (s + blockX - 1) / blockX;
        int64_t ceilKv = (s + blockY - 1) / blockY;
        int64_t blockShapeData[2] = {blockX, blockY};
        int64_t actualSeqData[1] = {s};

        gert::TilingContextPara tilingContextPara(
            "BSASelectBlockMask",
            {// 0: query
             {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
             // 1: key
             {{{b, n, s, d}, {b, n, s, d}}, ge::DT_FLOAT16, ge::FORMAT_ND},
             // 2: block_shape
             {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)blockShapeData},
             // 3: post_block_shape
             {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
             // 4: actual_seq_lengths
             {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
             // 5: actual_seq_lengths_kv
             {{{b}, {b}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)actualSeqData},
             // 6: actual_block_len_query
             {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND},
             // 7: actual_block_len_key
             {{{-1}, {-1}}, ge::DT_UNDEFINED, ge::FORMAT_ND}},
            {// 0: block_sparse_mask_out
             {{{b, n, ceilQ, ceilKv}, {b, n, ceilQ, ceilKv}}, ge::DT_INT8, ge::FORMAT_ND}},
            {{"q_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
             {"kv_input_layout", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
             {"num_key_value_heads", Ops::Transformer::AnyValue::CreateFrom<int64_t>(n)},
             {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
             {"sparsity", Ops::Transformer::AnyValue::CreateFrom<float>(0.5f)}},
            &compileInfo);

        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo)) << "s=" << s;
        auto* tilingData = reinterpret_cast<optiling::BSASelectBlockMaskTilingData*>(tilingInfo.tilingData.get());
        auto& out = tilingData->outputParams;
        uint64_t base = out.get_qCmpSize() + out.get_kCmpSize() + out.get_attnScoreSize();
        uint64_t postStagingOffset = (base + 511) / 512 * 512;
        uint64_t softmaxTmpOffset = (postStagingOffset + out.get_postStagingSize() + 511) / 512 * 512;
        uint64_t kernelLayoutEnd = softmaxTmpOffset + out.get_softmaxTmpSize() + out.get_topkWorkspaceSize() +
                                   out.get_partSumSize() + out.get_partMaxSize();
        EXPECT_EQ(out.get_totalWorkspaceSize(), kernelLayoutEnd) << "s=" << s;
        ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
        EXPECT_GE(tilingInfo.workspaceSizes[0], kernelLayoutEnd) << "s=" << s;
    }
}
