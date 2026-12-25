/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_scatter_pa_kv_cache_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/scatter_pa_kv_cache_tiling.h"

using namespace std;

class ScatterPaKvCacheTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterPaKvCacheTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "ScatterPaKvCacheTilingTest TearDown" << std::endl;
    }
};

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_wrong_dim)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 128}, {102, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_cache_wrong_dim)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 128}, {306, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_slot_mapping_wrong_dim)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102, 1}, {102, 1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_dtype_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_unsupported_dtype)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_value_wrong_dim)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 128}, {102, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_value_cache_wrong_dim)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 128}, {306, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_dim_num_5d)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 1, 1, 128}, {102, 1, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_value_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{64, 1, 128}, {64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_value_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 2, 128}, {102, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_value_cache_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{200, 128, 1, 128}, {200, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_value_cache_dim2_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_value_dtype_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nz_key_cache_3d)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 128}, {306, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nz_k_head_size_not_aligned)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 100}, {102, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 100}, {306, 128, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 100}, {102, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 100}, {306, 128, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 100}, {306, 128, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 100}, {306, 128, 1, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_key_value_dim_num_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 1, 128}, {102, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_norm_vhead_size_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_norm_kc_vc_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 64, 1, 128}, {306, 64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 64, 1, 128}, {306, 64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_khead_not_aligned)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 100}, {306, 1, 128, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 100}, {306, 1, 128, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 100}, {306, 1, 128, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 100}, {306, 1, 128, 100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_numblocks_too_small)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 1, 16, 128}, {2, 1, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 1, 16, 128}, {2, 1, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 1, 16, 128}, {2, 1, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 1, 16, 128}, {2, 1, 16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_numhead_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 2, 128, 128}, {306, 2, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 2, 128, 128}, {306, 2, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 2, 128, 128}, {306, 2, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 2, 128, 128}, {306, 2, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_kc_vc_dim2_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 64, 128}, {306, 1, 64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 64, 128}, {306, 1, 64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_kv_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{64, 1, 128}, {64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_kv_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 2, 128}, {102, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_khead_kc_dim3_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_vhead_vc_dim3_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 64}, {306, 1, 128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nhsd_kc_vc_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{200, 1, 128, 128}, {200, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 1, 128, 128}, {306, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{200, 1, 128, 128}, {200, 1, 128, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("NHSD")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_compress_alibi_head_not_align_32)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    // bf16 head=13 -> 26B, not 32B-aligned
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{256, 1, 13}, {256, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{256, 1, 1, 13}, {256, 1, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{256, 1, 13}, {256, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{256, 1, 1, 13}, {256, 1, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{256, 1, 1, 13}, {256, 1, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{256, 1, 1, 13}, {256, 1, 1, 13}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_compress_rope_head_not_align_32)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    // bf16 head=8 -> 16B, not 32B-aligned
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{16, 2, 8}, {16, 2, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{20, 1, 1, 8}, {20, 1, 1, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{16, 2, 8}, {16, 2, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{20, 1, 1, 8}, {20, 1, 1, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{20, 1, 1, 8}, {20, 1, 1, 8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{20, 1, 1, 8}, {20, 1, 1, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Rope")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_arch35_alibi_key_head_size_mismatch)
{
    // ascend950 arch35 tiling: Alibi模式下key.dim3(128)与key_cache.dim3(64)不一致必须被拒绝，否则写入跨slot
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_arch35_alibi_value_head_size_mismatch)
{
    // ascend950 arch35 tiling: Alibi模式下value.dim3(128)与value_cache.dim3(64)不一致必须被拒绝
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{2, 8, 2, 64}, {2, 8, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 1, 64}, {16, 8, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo, "Ascend950");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_compress_kc_dim2_not_1)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_compress_lens_2d)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{10, 10}, {10, 10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_seq_lens_2d)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{10, 10}, {10, 10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Alibi")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_siso_khead_kc_dim3_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_siso_numblocks_too_small)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 8, 1, 128}, {2, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 8, 1, 128}, {2, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nz_kv_dim0_mismatch_dual)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{64, 1, 128}, {64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nz_kv_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 2, 128}, {102, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nz_kc_vc_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 4, 128, 16}, {306, 4, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 4, 128, 16}, {306, 4, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_strides_size_lt_2)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_offsets_size_lt_2)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_nct_valid_strides_offsets)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({128, 128})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    // TEMPLATE_NORM_NCT=7, numTokens<SMALL_TOKEN -> tilingKey = 1000*7+1
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 7001);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_siso_nct_strides_size_lt_2)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_khead_kc_dim3_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_numblocks_too_small)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 16, 1, 128}, {2, 16, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 16, 1, 128}, {2, 16, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 16, 1, 128}, {2, 16, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 16, 1, 128}, {2, 16, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_numhead_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 2, 128}, {306, 128, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_kc_vc_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 64, 1, 128}, {306, 64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 64, 1, 128}, {306, 64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_kv_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{64, 1, 128}, {64, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_kv_dim1_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 2, 128}, {102, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_vhead_vc_dim3_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 64}, {306, 128, 1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_error_nct_kc_vc_dim0_mismatch)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{200, 128, 1, 128}, {200, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{200, 128, 1, 128}, {200, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Nct")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

namespace {

// kernel 侧用 numBlocks * blockSize 判定 slotMapping 上界，这里保证 membase tiling 真的下发了这两个字段，
// 避免 numBlocks 恒为 0 时所有合法 token 被当成越界跳过。
// 字段顺序见 scatter_pa_kv_cache_tiling.h 中的 TilingData 定义：numBlocks 为第 21 个、blockSize 为第 22 个字段
void ExpectMembaseTilingDataPublished(const gert::TilingContextPara& tilingContextPara, int64_t expectTilingKey,
                                      int64_t expectNumBlocks, int64_t expectBlockSize)
{
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_EQ(tilingInfo.tilingDataSize / sizeof(int64_t), 41U);
    const int64_t* data = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(data[20], expectNumBlocks);
    EXPECT_EQ(data[21], expectBlockSize);
}

} // namespace

TEST_F(ScatterPaKvCacheTilingTest, tiling_normal_publish_num_blocks)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    // TEMPLATE_NORMAL=1，numTokens < SMALL_TOKEN -> tilingKey = 1000*1+1；cache 容量 = 306*128
    ExpectMembaseTilingDataPublished(tilingContextPara, 1001, 306, 128);
}

TEST_F(ScatterPaKvCacheTilingTest, tiling_nz_publish_num_blocks)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ScatterPaKvCache",
        {
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_NZ")},
            {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
            {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})},
        },
        &compileInfo);
    // TEMPLATE_NZ=2，NZ 恒走 fully load -> tilingKey = 1000*2+1；NZ 下 blockSize 取倒数第二维（128）
    ExpectMembaseTilingDataPublished(tilingContextPara, 2001, 306, 128);
}

namespace {
using TensorDesc = gert::TilingContextPara::TensorDescription;

bool RunArch35Tiling(const gert::TilingContextPara& para, uint64_t expectKey = 0)
{
    TilingInfo tilingInfo;
    if (!ExecuteTiling(para, tilingInfo)) {
        return false;
    }
    if (expectKey != 0) {
        EXPECT_EQ(tilingInfo.tilingKey, expectKey);
    }
    return true;
}

gert::TilingContextPara MakeDualArch35(const std::vector<TensorDesc>& inputs, const std::string& cacheMode,
                                       const std::string& scatterMode, const std::string& opName = "ScatterPaKvCache")
{
    static optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    std::vector<TensorDesc> outputs = {inputs[1], inputs[4]};
    return gert::TilingContextPara(
        opName, inputs, outputs,
        {{"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(cacheMode)},
         {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(scatterMode)},
         {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({128, 128})},
         {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})}},
        &compileInfo, "Ascend950");
}
} // namespace

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_dual_not_fully_load)
{
    std::vector<TensorDesc> inputs = {
        {{{100, 1, 131072}, {100, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 131072}, {306, 128, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{100, 1, 131072}, {100, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 131072}, {306, 128, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_float4_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_siso_success)
{
    optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {inputs[1]};
    gert::TilingContextPara para("ScatterPaCache", inputs, outputs,
                                 {{"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("Norm")},
                                  {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("None")},
                                  {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
                                  {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0})}},
                                 &compileInfo, "Ascend950");
    EXPECT_TRUE(RunArch35Tiling(para));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_rope_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "Rope")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_rope_dual_not_fully_load)
{
    std::vector<TensorDesc> inputs = {
        {{{2, 8, 2, 65536}, {2, 8, 2, 65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 65536}, {16, 8, 1, 65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 8, 2, 65536}, {2, 8, 2, 65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 65536}, {16, 8, 1, 65536}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "Rope")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_alibi_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "Alibi")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_omni_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2, 8, 2, 128}, {2, 8, 2, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 8, 1, 128}, {16, 8, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "Omni")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nz_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 8, 128, 16}, {306, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "PA_NZ", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nz_dual_not_fully_load)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 131072}, {102, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 8192, 1, 16}, {306, 8192, 1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 131072}, {102, 1, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 8192, 1, 16}, {306, 8192, 1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "PA_NZ", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nz_dual_5d_success)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 1, 8, 128, 16}, {306, 1, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 1, 8, 128, 16}, {306, 1, 8, 128, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "PA_NZ", "None")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nct_dual_success)
{
    std::vector<TensorDesc> inputs = {
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "Nct")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_noncontiguous_success)
{
    TensorDesc key({{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND});
    key.hasStride_ = true;
    key.stride_.SetDimNum(3);
    key.stride_.SetStride(0, 256);
    key.stride_.SetStride(1, 128);
    key.stride_.SetStride(2, 1);
    std::vector<TensorDesc> inputs = {
        key,
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{102}, {102}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{102, 1, 128}, {102, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{306, 128, 1, 128}, {306, 128, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    EXPECT_TRUE(RunArch35Tiling(MakeDualArch35(inputs, "Norm", "None")));
}

namespace {

TensorDesc MakeArch35Td(const std::vector<int64_t>& shape, ge::DataType dtype = ge::DT_FLOAT16)
{
    gert::StorageShape storageShape;
    storageShape.MutableShape().SetDimNum(shape.size());
    storageShape.MutableStorageShape().SetDimNum(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        storageShape.MutableShape().SetDim(i, shape[i]);
        storageShape.MutableStorageShape().SetDim(i, shape[i]);
    }
    return TensorDesc(storageShape, dtype, ge::FORMAT_ND);
}

gert::TilingContextPara MakeArch35Para(const std::vector<TensorDesc>& inputs, const std::string& cacheMode,
                                       const std::string& scatterMode, const std::string& opName = "ScatterPaKvCache",
                                       const std::vector<int64_t>& strides = {128, 128},
                                       const std::vector<int64_t>& offsets = {0, 0})
{
    static optiling::ScatterPaKvCacheCompileInfo compileInfo = {64, 262144};
    std::vector<TensorDesc> outputs;
    if (opName == "ScatterPaCache") {
        outputs = {inputs[1]};
    } else {
        outputs = {inputs[1], inputs[4]};
    }
    return gert::TilingContextPara(opName, inputs, outputs,
                                   {{"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(cacheMode)},
                                    {"scatter_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(scatterMode)},
                                    {"strides", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                    {"offsets", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(offsets)}},
                                   &compileInfo, "Ascend950");
}

std::vector<TensorDesc> Arch35NormalDualInputs()
{
    return {
        MakeArch35Td({102, 1, 128}), MakeArch35Td({306, 128, 1, 128}), MakeArch35Td({102}, ge::DT_INT32),
        MakeArch35Td({102, 1, 128}), MakeArch35Td({306, 128, 1, 128}),
    };
}

std::vector<TensorDesc> Arch35NzDualInputs()
{
    return {
        MakeArch35Td({102, 1, 128}), MakeArch35Td({306, 8, 128, 16}), MakeArch35Td({102}, ge::DT_INT32),
        MakeArch35Td({102, 1, 128}), MakeArch35Td({306, 8, 128, 16}),
    };
}

std::vector<TensorDesc> Arch35CompressDualInputs()
{
    return {
        MakeArch35Td({2, 8, 2, 128}),    MakeArch35Td({16, 8, 1, 128}),   MakeArch35Td({2, 2}, ge::DT_INT32),
        MakeArch35Td({2, 8, 2, 128}),    MakeArch35Td({16, 8, 1, 128}),   MakeArch35Td({2, 2}, ge::DT_INT32),
        MakeArch35Td({4}, ge::DT_INT32), MakeArch35Td({2}, ge::DT_INT32),
    };
}

std::vector<TensorDesc> Arch35CompressSisoInputs(ge::DataType keyDtype = ge::DT_FLOAT8_E5M2)
{
    return {
        MakeArch35Td({2, 8, 2, 128}, keyDtype), MakeArch35Td({16, 8, 1, 128}, keyDtype),
        MakeArch35Td({2, 2}, ge::DT_INT32),     MakeArch35Td({2, 2}, ge::DT_INT32),
        MakeArch35Td({4}, ge::DT_INT32),        MakeArch35Td({2}, ge::DT_INT32),
    };
}

std::vector<TensorDesc> Arch35SisoNormalInputs(ge::DataType keyDtype = ge::DT_FLOAT16)
{
    return {
        MakeArch35Td({102, 1, 128}, keyDtype),
        MakeArch35Td({306, 128, 1, 128}, keyDtype),
        MakeArch35Td({102}, ge::DT_INT32),
    };
}

TensorDesc MakeNonContiguousTd(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
                               ge::DataType dtype = ge::DT_FLOAT16)
{
    TensorDesc tensorDesc = MakeArch35Td(shape, dtype);
    tensorDesc.hasStride_ = true;
    tensorDesc.stride_.SetDimNum(strides.size());
    for (size_t i = 0; i < strides.size(); ++i) {
        tensorDesc.stride_.SetStride(i, strides[i]);
    }
    return tensorDesc;
}

} // namespace

TEST_F(ScatterPaKvCacheTilingTest, arch35_normal_shape_validation_errors)
{
    const auto baseInputs = Arch35NormalDualInputs();
    {
        auto inputs = baseInputs;
        inputs[2] = MakeArch35Td({101}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 128, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 128, 1, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({101, 1, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({102, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({306, 128, 1, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nz_shape_validation_errors)
{
    const auto baseInputs = Arch35NzDualInputs();
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 8, 128, 8});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[2] = MakeArch35Td({101}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 7, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 1, 7, 128, 16});
        inputs[4] = MakeArch35Td({306, 1, 8, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 2, 8, 128, 16});
        inputs[4] = MakeArch35Td({306, 1, 8, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({101, 1, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({102, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({306, 8, 64, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({307, 8, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({306, 8, 128, 8});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({306, 7, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 1, 8, 128, 16});
        inputs[4] = MakeArch35Td({306, 1, 7, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({306, 1, 8, 128, 16});
        inputs[4] = MakeArch35Td({306, 2, 8, 128, 16});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_rope_shape_validation_errors)
{
    const auto baseInputs = Arch35CompressDualInputs();
    {
        auto inputs = baseInputs;
        inputs[7] = MakeArch35Td({3}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[2] = MakeArch35Td({2, 3}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({16, 8, 1, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({16, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[6] = MakeArch35Td({8}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({3, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 7, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 8, 3, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 8, 2, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({16, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_alibi_shape_validation_errors)
{
    const auto baseInputs = Arch35CompressDualInputs();
    {
        auto inputs = baseInputs;
        inputs[7] = MakeArch35Td({3}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({16, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[1] = MakeArch35Td({16, 8, 1, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[2] = MakeArch35Td({2, 3}, ge::DT_INT32);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({3, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 7, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[4] = MakeArch35Td({16, 8, 2, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 8, 2, 64});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
    {
        auto inputs = baseInputs;
        inputs[3] = MakeArch35Td({2, 8, 3, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Alibi")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_compress_not_fully_load)
{
    auto build = [](int64_t headSize) {
        return std::vector<TensorDesc>{
            MakeArch35Td({2, 8, 2, headSize}), MakeArch35Td({16, 8, 1, headSize}), MakeArch35Td({2, 2}, ge::DT_INT32),
            MakeArch35Td({2, 8, 2, headSize}), MakeArch35Td({16, 8, 1, headSize}), MakeArch35Td({2, 2}, ge::DT_INT32),
            MakeArch35Td({4}, ge::DT_INT32),   MakeArch35Td({2}, ge::DT_INT32),
        };
    };
    auto omni = build(65536);
    EXPECT_TRUE(RunArch35Tiling(MakeArch35Para(omni, "Norm", "Omni")));
    auto alibi = build(65536);
    EXPECT_TRUE(RunArch35Tiling(MakeArch35Para(alibi, "Norm", "Alibi")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_compress_siso_fp8_unsupported)
{
    const auto baseInputs = Arch35CompressSisoInputs(ge::DT_FLOAT8_E5M2);
    EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(baseInputs, "Norm", "Rope", "ScatterPaCache")));
    EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(baseInputs, "Norm", "Omni", "ScatterPaCache")));
    EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(baseInputs, "Norm", "Alibi", "ScatterPaCache")));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_fp4_odd_head_and_nz_align_errors)
{
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 128, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 128, 1, 127}, ge::DT_FLOAT4_E2M1),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({102, 1, 128}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 128, 1, 128}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 128, 1, 127}, ge::DT_FLOAT4_E2M1),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 2, 128, 64}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 2, 128, 64}, ge::DT_FLOAT4_E2M1),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({102, 1, 128}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 2, 128, 64}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 127}, ge::DT_FLOAT4_E2M1),
            MakeArch35Td({306, 2, 128, 64}, ge::DT_FLOAT4_E2M1),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({102, 1, 20}), MakeArch35Td({306, 2, 128, 16}), MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 20}), MakeArch35Td({306, 2, 128, 16}),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_dtype_and_shape_attr_errors)
{
    {
        auto inputs = Arch35NormalDualInputs();
        inputs[3].dtype_ = ge::DT_BF16;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = Arch35NzDualInputs();
        inputs[1].dtype_ = ge::DT_BF16;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = Arch35NzDualInputs();
        inputs[4].dtype_ = ge::DT_BF16;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        inputs[2].dtype_ = ge::DT_FLOAT16;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        for (size_t idx : {0U, 1U, 3U, 4U}) {
            inputs[idx].dtype_ = ge::DT_INT64;
        }
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = Arch35SisoNormalInputs(ge::DT_FLOAT16);
        inputs[1].dtype_ = ge::DT_BF16;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None", "ScatterPaCache")));
    }
    {
        auto inputs = Arch35SisoNormalInputs(ge::DT_DOUBLE);
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None", "ScatterPaCache")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        inputs[3] = MakeArch35Td({102, 1, 1, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        inputs[0] = MakeArch35Td({102, 128});
        inputs[3] = MakeArch35Td({102, 128});
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_template_type_auto_select_and_errors)
{
    {
        auto inputs = Arch35CompressDualInputs();
        EXPECT_TRUE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeArch35Td({2, 8, 2, 128}), MakeArch35Td({16, 8, 1, 128}), MakeArch35Td({2, 2}, ge::DT_INT32),
            MakeArch35Td({2, 8, 2, 128}), MakeArch35Td({16, 8, 1, 128}),
        };
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "None")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "BadMode")));
    }
    {
        auto inputs = Arch35NormalDualInputs();
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "BadCache", "None")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nct_strides_offsets_errors)
{
    auto baseInputs = Arch35NormalDualInputs();
    EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(baseInputs, "Norm", "Nct", "ScatterPaKvCache", {1}, {0, 0})));
    EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(baseInputs, "Norm", "Nct", "ScatterPaKvCache", {1, 1}, {0})));
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_compress_optional_dtype_errors)
{
    {
        auto inputs = Arch35CompressDualInputs();
        inputs[5].dtype_ = ge::DT_INT64;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = Arch35CompressDualInputs();
        inputs[7].dtype_ = ge::DT_INT64;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
    {
        auto inputs = Arch35CompressDualInputs();
        inputs[6].dtype_ = ge::DT_INT64;
        EXPECT_FALSE(RunArch35Tiling(MakeArch35Para(inputs, "Norm", "Rope")));
    }
}

TEST_F(ScatterPaKvCacheTilingTest, arch35_nz_noncontiguous_variants_success)
{
    {
        auto inputs = Arch35NzDualInputs();
        inputs[0] = MakeNonContiguousTd({102, 1, 128}, {512, 128, 1});
        EXPECT_TRUE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
    {
        auto inputs = std::vector<TensorDesc>{
            MakeNonContiguousTd({102, 1, 128}, {512, 128, 1}),
            MakeArch35Td({306, 1, 8, 128, 16}),
            MakeArch35Td({102}, ge::DT_INT32),
            MakeArch35Td({102, 1, 128}),
            MakeArch35Td({306, 1, 8, 128, 16}),
        };
        EXPECT_TRUE(RunArch35Tiling(MakeArch35Para(inputs, "PA_NZ", "None")));
    }
}
