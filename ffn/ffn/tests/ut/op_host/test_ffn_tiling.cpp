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
 * \file test_ffn_tiling.cpp
 * \brief FFN tiling 用例（干扰项：tiling 门禁要求 tests/ut 下存在用例）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../op_host/ffn_tiling.h"
#include "gmm_csv_ge_parse_utils.h"
#include "tiling_case_executor.h"

namespace {
using TilingContextPara = gert::TilingContextPara;
using TensorDesc = gert::TilingContextPara::TensorDescription;
using Attr = gert::TilingContextPara::OpAttr;
using Value = Ops::Transformer::AnyValue;

using FFNCompileInfo = optiling::FFNCompileInfo;

FFNCompileInfo MakeCompileInfo()
{
    FFNCompileInfo info{};
    info.blockDim = 40;
    info.coreNum = 40;
    info.aivCoreNum = 40;
    info.aicCoreNum = 20;
    info.ubSize = 196608;
    info.l1Size = 524288;
    info.l0ASize = 65536;
    info.l0BSize = 65536;
    info.l0CSize = 131072;
    info.sysWorkspaceSize = 16777216;
    info.socVersion = platform_ascendc::SocVersion::ASCEND910B;
    return info;
}

TensorDesc MakeTensor(const std::vector<int64_t>& shape, ge::DataType dtype)
{
    return TensorDesc(ops::ut::MakeGertStorageShape(shape), dtype, ge::FORMAT_ND);
}

// 非 MoE FFN：x[M, K] × weight1[K, N1]、weight2[N1, N2]；expert_tokens 缺省。
std::vector<TensorDesc> MakePlainFfnInputs(int64_t m, int64_t k, int64_t n1, int64_t n2, ge::DataType dtype)
{
    return {
        MakeTensor({m, k}, dtype),
        MakeTensor({k, n1}, dtype),
        MakeTensor({n1, n2}, dtype),
        TensorDesc(gert::StorageShape{}, ge::DT_INT64, ge::FORMAT_ND), // expert_tokens: absent
        TensorDesc(gert::StorageShape{}, dtype, ge::FORMAT_ND),        // bias1: absent
        TensorDesc(gert::StorageShape{}, dtype, ge::FORMAT_ND),        // bias2: absent
    };
}

std::vector<TensorDesc> MakeGluFfnInputs(int64_t m, int64_t k, int64_t n1, int64_t n2, ge::DataType dtype)
{
    return {
        MakeTensor({m, k}, dtype),
        MakeTensor({k, n1}, dtype),
        MakeTensor({n1 / 2, n2}, dtype),
        TensorDesc(gert::StorageShape{}, ge::DT_INT64, ge::FORMAT_ND), // expert_tokens: absent
        TensorDesc(gert::StorageShape{}, dtype, ge::FORMAT_ND),        // bias1: absent
        TensorDesc(gert::StorageShape{}, dtype, ge::FORMAT_ND),        // bias2: absent
    };
}

std::vector<TensorDesc> MakeMsdFfnInputs(int64_t m, int64_t k1, int64_t n1, int64_t n2, int64_t expertNum)
{
    return {
        MakeTensor({m, k1}, ge::DT_FLOAT16),
        MakeTensor({expertNum, k1, n1}, ge::DT_INT8),
        MakeTensor({expertNum, n1, n2}, ge::DT_INT8),
        MakeTensor({expertNum}, ge::DT_INT64),
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT16, ge::FORMAT_ND), // bias1: absent
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT16, ge::FORMAT_ND), // bias2: absent
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT, ge::FORMAT_ND),   // scale: absent
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT, ge::FORMAT_ND),   // offset: absent
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT, ge::FORMAT_ND),   // deqScale1: absent
        TensorDesc(gert::StorageShape{}, ge::DT_FLOAT, ge::FORMAT_ND),   // deqScale2: absent
        MakeTensor({expertNum, n1}, ge::DT_FLOAT16),
        MakeTensor({expertNum, n2}, ge::DT_FLOAT16),
        MakeTensor({expertNum, n1}, ge::DT_FLOAT16),
        MakeTensor({expertNum, n2}, ge::DT_FLOAT16),
    };
}

std::vector<Attr> MakePlainFfnAttrs(const std::string& activation, int64_t innerPrecise)
{
    return {
        Attr("activation", Value::CreateFrom<std::string>(activation)),
        Attr("inner_precise", Value::CreateFrom<int64_t>(innerPrecise)),
        Attr("output_dtype", Value::CreateFrom<int64_t>(-1)),
        Attr("tokens_index_flag", Value::CreateFrom<bool>(false)),
    };
}

class FFNTilingTest : public testing::Test {};

// 合法 fp16 输入应当 tiling 成功并产出 tiling data。
TEST_F(FFNTilingTest, PlainFfnFp16Succeeds)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara context("FFN", MakePlainFfnInputs(1024, 4096, 2048, 4096, ge::DT_FLOAT16),
                              {MakeTensor({1024, 4096}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("gelu", 0), &compileInfo,
                              "Ascend910B", 40, 196608);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_GT(result.tilingDataSize, 0U);
    EXPECT_GT(result.blockNum, 0U);
}

// inner_precise 决定高精度 / 高性能两个分支，两条路径的 tiling key 必须不同。
TEST_F(FFNTilingTest, InnerPreciseSelectsDifferentTilingKey)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara highPrecision("FFN", MakePlainFfnInputs(1024, 4096, 2048, 4096, ge::DT_FLOAT16),
                                    {MakeTensor({1024, 4096}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("gelu", 0),
                                    &compileInfo, "Ascend910B", 40, 196608);
    TilingContextPara highPerformance("FFN", MakePlainFfnInputs(1024, 4096, 2048, 4096, ge::DT_FLOAT16),
                                      {MakeTensor({1024, 4096}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("gelu", 1),
                                      &compileInfo, "Ascend910B", 40, 196608);
    TilingInfo preciseResult;
    TilingInfo performanceResult;
    ASSERT_TRUE(ExecuteTiling(highPrecision, preciseResult));
    ASSERT_TRUE(ExecuteTiling(highPerformance, performanceResult));
    EXPECT_NE(preciseResult.tilingKey, performanceResult.tilingKey);
}

// 未支持的 activation 必须被拒绝，而不是带着非法 activeType 继续 tiling。
TEST_F(FFNTilingTest, UnknownActivationFails)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara context("FFN", MakePlainFfnInputs(1024, 4096, 2048, 4096, ge::DT_FLOAT16),
                              {MakeTensor({1024, 4096}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("not_an_activation", 0),
                              &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

// 块数乘法必须整体在 64 位下计算：这些中间值在旧的 uint32 实现里会先回绕。
TEST_F(FFNTilingTest, BlockCountKeeps64BitIntermediate)
{
    EXPECT_EQ(optiling::CalcBlockCount64(65536, 1, 65536, 1), 1ULL << 32);
    EXPECT_EQ(optiling::CalcBlockCount64(70000, 1, 70000, 1), 4900000000ULL);
    EXPECT_EQ(optiling::CalcBlockCount64(131072, 16, 65536, 64), (131072ULL / 16) * (65536ULL / 64));
}

// 按 coreNum 向上取整同样要保持 64 位，不能先把 blockDim 截回 32 位。
TEST_F(FFNTilingTest, CoreNumRoundUpKeeps64BitIntermediate)
{
    constexpr uint64_t blockDim = (1ULL << 32) + 1;
    EXPECT_EQ(optiling::RoundUpToCoreNum64(blockDim, 40), ((blockDim + 39) / 40) * 40);
    // 已对齐的 64 位 blockDim 必须原样返回：2^32 超过 32 位且是 40 的整数倍。
    constexpr uint64_t alignedBlockDim = 40ULL * (1ULL << 27);
    EXPECT_GT(alignedBlockDim, 1ULL << 32);
    EXPECT_EQ(optiling::RoundUpToCoreNum64(alignedBlockDim, 40), alignedBlockDim);
    EXPECT_EQ(optiling::RoundUpToCoreNum64(4900000000ULL, 192), ((4900000000ULL + 191) / 192) * 192);
}

// x 的 dtype 不在 {fp16, int8, bf16} 之内时必须失败。
TEST_F(FFNTilingTest, UnsupportedInputDtypeFails)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara context("FFN", MakePlainFfnInputs(1024, 4096, 2048, 4096, ge::DT_FLOAT),
                              {MakeTensor({1024, 4096}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("gelu", 0), &compileInfo,
                              "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

// n2 为 0 时走早退分支：tiling key 与 blockDim 都置 0 并返回成功，不进入 mm 计算。
TEST_F(FFNTilingTest, EmptyN2ReturnsSuccessWithZeroBlockDim)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara context("FFN", MakePlainFfnInputs(1024, 4096, 2048, 0, ge::DT_FLOAT16),
                              {MakeTensor({1024, 0}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("gelu", 0), &compileInfo,
                              "Ascend910B", 40, 196608);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    EXPECT_EQ(result.blockNum, 0U);
}

TEST_F(FFNTilingTest, GluRejectsOutputWidthNotEqualInputWidth)
{
    auto compileInfo = MakeCompileInfo();
    TilingContextPara context("FFN", MakeGluFfnInputs(16, 16, 64, 64, ge::DT_FLOAT16),
                              {MakeTensor({16, 16}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("swiglu", 1), &compileInfo,
                              "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(FFNTilingTest, GluWorkspaceCalculationKeeps64BitSize)
{
    auto compileInfo = MakeCompileInfo();
    constexpr int64_t m = 1048576;
    TilingContextPara context("FFN", MakeGluFfnInputs(m, 16, 4096, 16, ge::DT_FLOAT16),
                              {MakeTensor({m, 16}, ge::DT_FLOAT16)}, MakePlainFfnAttrs("swiglu", 1), &compileInfo,
                              "Ascend910B", 40, 196608);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    ASSERT_FALSE(result.workspaceSizes.empty());
    EXPECT_GE(result.workspaceSizes[0], static_cast<int64_t>((1ULL << 32) + 16ULL * 1024 * 1024));
}

TEST_F(FFNTilingTest, MsdWorkspaceReservesWorstCaseTokenDistribution)
{
    auto compileInfo = MakeCompileInfo();
    constexpr int64_t m = 512;
    constexpr int64_t k1 = 2560;
    constexpr int64_t n1 = 1536;
    constexpr int64_t n2 = 2560;
    constexpr int64_t expertNum = 64;
    TilingContextPara context("FFN", MakeMsdFfnInputs(m, k1, n1, n2, expertNum), {MakeTensor({m, k1}, ge::DT_FLOAT16)},
                              MakePlainFfnAttrs("relu", 0), &compileInfo, "Ascend910B", 40, 196608);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(context, result));
    ASSERT_FALSE(result.workspaceSizes.empty());
    EXPECT_GE(result.workspaceSizes[0], static_cast<int64_t>(104923136ULL));
}
} // namespace
