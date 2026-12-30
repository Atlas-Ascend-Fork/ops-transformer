/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_chunk_gated_delta_rule_tiling.cpp
 * \brief Chunk Gated Delta Rule Tiling 单元测试
 *
 * 测试类别:
 *   - 基础正确性测试（有/无 gamma）
 *   - 不同 shape 组合测试（batch、heads、dims）
 *   - 边界测试（较大 shape、维度约束）
 *   - GQA 模式测试（Grouped Query Attention）
 *   - scale 参数变化测试
 *   - 异常输入测试（nv 不是 nk 的整数倍）
 *   - dtype 异常测试（输入/输出/gamma dtype 错误）
 *   - shape/rank 异常测试（rank 错误、维度不匹配、输出 shape 错误）
 *   - format 异常测试（不支持的 tensor format）
 *
 * 约束条件:
 *   - nv 必须是 nk 的整数倍（nv % nk == 0）
 *   - nk, nv 最大为 64
 *   - dk, dv 最大为 128
 *   - bs（batch size）最大为 8
 */

#include <iostream>
#include <vector>
#include <string>
#include <gtest/gtest.h>

#include "../../../op_host/chunk_gated_delta_rule_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;
using namespace optiling;

// ============================================================================
// 约束常量
// ============================================================================
constexpr uint32_t MAX_BATCH_SIZE = 8;
constexpr uint32_t MAX_HEAD_NUM = 64;
constexpr uint32_t MAX_DIM = 128;

class ChunkGatedDeltaRuleTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        // std::cout << "ChunkGatedDeltaRuleTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        // std::cout << "ChunkGatedDeltaRuleTilingTest TearDown" << std::endl;
    }
};

// ============================================================================
// 1. 基础正确性测试 - 有/无 gamma
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, BasicWithGamma)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8; // nv = 2 * nk, 符合约束
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 0UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, BasicWithoutGamma)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 0UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, BasicFp32StateWithoutGamma)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo, "Ascend950");

    int64_t expectTilingKey = 1UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 16U * 1024U * 1024U);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, BasicFp32StateWithGamma)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo, "Ascend950");

    int64_t expectTilingKey = 11UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, BasicFp32StateWithoutGammaArch22)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 1UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_GT(tilingInfo.workspaceSizes[0], 16LL * 1024LL * 1024LL);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(ChunkGatedDeltaRule::ChunkGatedDeltaRuleTilingData));
    const auto* tilingData =
        reinterpret_cast<const ChunkGatedDeltaRule::ChunkGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->stateIsFp32, 1);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, BasicFp32StateWithGammaArch22)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 100;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 128;
    uint32_t dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 11UL;
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_GT(tilingInfo.workspaceSizes[0], 16LL * 1024LL * 1024LL);
}

TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_Fp32InitialState_Bf16FinalState)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    uint32_t bs = 2;
    uint32_t seqLen = 64;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4;
    uint32_t nv = 8;
    uint32_t dk = 64;
    uint32_t dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 2. 不同 batch size 测试
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, SingleBatch)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 1;
    uint32_t seqLen = 64;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4, nv = 4, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, MaxBatch8)
{
    // 最大batch = 8
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 8; // 最大值
    uint32_t seqLen = 32;
    uint32_t t = bs * seqLen;
    uint32_t nk = 4, nv = 4, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 3. GQA 模式测试（nv 是 nk 的整数倍）
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, GQA_2x)
{
    // GQA: nv = 2 * nk
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64; // nv = 2 * nk

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, GQA_4x)
{
    // GQA: nv = 4 * nk
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 2, nv = 8, dk = 64, dv = 64; // nv = 4 * nk

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, MaxHeads48)
{
    // 最大head数 nk=nv=48
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 48, nv = 48, dk = 32, dv = 32; // nk, nv = 48 (最大值)

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 4. 不同维度测试
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, Dim128)
{
    // 最大维度 dk=dv=128
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 4, dk = 128, dv = 128; // dk, dv = 128 (最大值)

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, DifferentDKDV)
{
    // dk != dv
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 4, dk = 64, dv = 128;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 5. scale 参数变化测试
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, ScaleInvSqrt)
{
    // scale = 1/sqrt(dk) = 1/sqrt(64) = 0.125
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 4, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.125f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 6. 异常输入测试 - nv 不是 nk 的整数倍（期望失败）
// ============================================================================
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_NvNotMultipleOfNk_3_4)
{
    // nv=3, nk=4: 3 % 4 != 0, 期望失败
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 3, dk = 64, dv = 64; // nv 不是 nk 的倍数

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_NvNotMultipleOfNk_5_4)
{
    // nv=5, nk=4: 5 % 4 != 0, 期望失败
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 5, dk = 64, dv = 64; // nv 不是 nk 的倍数

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_NvNotMultipleOfNk_7_8)
{
    // nv=7, nk=8: 7 % 8 != 0, 期望失败
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 8, nv = 7, dk = 64, dv = 64; // nv 不是 nk 的倍数

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}
// ============================================================================
// 7. Dtype 异常场景（期望失败）
// ============================================================================
// 输出 out 的 dtype 非 BF16，期望在 AnalyzeDtype 中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_OutDtype_Fp16)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// 输出 final_state 的 dtype 非 BF16，期望在 AnalyzeDtype 中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_FinalStateDtype_Fp16)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// actual_seq_lengths 的 dtype 非 INT32，期望在 AnalyzeDtype 中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_ActualSeqLengthsDtype_Int64)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT64, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// 可选输入 gamma 的 dtype 非 FLOAT，期望在 AnalyzeDtype 中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_GammaDtype_Bf16)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                               {gShape, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}
// ============================================================================
// 8. Shape / Rank 异常场景（期望失败）
// ============================================================================
// query 的 rank 错误（2 维而非 3 维），期望在 AnalyzeShapes 中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_QueryRank2)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, dk}, {t, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// query 和 key 的 Nk 维不一致，期望在输入 shape 一致性校验中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_QueryKeyNkMismatch)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk + 1, dk}, {t, nk + 1, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_QueryKeyDkMismatch)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk / 2}, {t, nk, dk / 2}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// final_state 的第一维错误地写成 T 而不是 B，期望在输出 shape 校验中被拦截
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_FinalStateShape_TInsteadOfB)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{t, nv, dv, dk}, {t, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// ============================================================================
// 9. Format 异常场景（期望失败）
// ============================================================================
// state 的 format 为当前不支持的 FRACTAL_NZ，期望在 AnalyzeFormat 阶段校验失败
TEST_F(ChunkGatedDeltaRuleTilingTest, Invalid_StateFormat_NZ)
{
    optiling::ChunkGatedDeltaRuleCompileInfo compileinfo = {48, 196608};
    uint32_t bs = 2, seqLen = 64, t = bs * seqLen;
    uint32_t nk = 4, nv = 8, dk = 64, dv = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{bs, nv, dv, dk}, {bs, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{bs}, {bs}};

    gert::TilingContextPara tilingContextPara("ChunkGatedDeltaRule",
                                              {{queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                               {stateShape, ge::DT_BF16, ge::FORMAT_FRACTAL_NZ},
                                               {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{{{t, nv, dv}, {t, nv, dv}}, ge::DT_BF16, ge::FORMAT_ND},
                                               {{{bs, nv, dv, dk}, {bs, nv, dv, dk}}, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)}},
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

namespace {
using ChunkData = ChunkGatedDeltaRule::ChunkGatedDeltaRuleTilingData;
using ChunkContext = gert::TilingContextPara;

class ChunkGatedDeltaRuleHost : public testing::TestWithParam<const char*> {
protected:
    ChunkGatedDeltaRuleCompileInfo compileInfo{64, 64, 262144};

    ChunkContext MakeContext(int64_t nv = 4, int64_t dk = 128, int64_t dv = 128, int64_t t = 65, int64_t b = 1)
    {
        gert::StorageShape qk = {{t, 1, dk}, {t, 1, dk}};
        gert::StorageShape v = {{t, nv, dv}, {t, nv, dv}};
        gert::StorageShape gate = {{t, nv}, {t, nv}};
        gert::StorageShape state = {{b, nv, dv, dk}, {b, nv, dv, dk}};
        return ChunkContext("ChunkGatedDeltaRule",
                            {{qk, DT_BF16, FORMAT_ND},
                             {qk, DT_BF16, FORMAT_ND},
                             {v, DT_BF16, FORMAT_ND},
                             {gate, DT_BF16, FORMAT_ND},
                             {state, DT_BF16, FORMAT_ND},
                             {{{b}, {b}}, DT_INT32, FORMAT_ND},
                             {gate, DT_FLOAT, FORMAT_ND}},
                            {{v, DT_BF16, FORMAT_ND}, {state, DT_BF16, FORMAT_ND}},
                            {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.125F)}}, &compileInfo,
                            GetParam());
    }

    void ExpectInvalid(const ChunkContext& context)
    {
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(context, info));
    }
};

TEST_P(ChunkGatedDeltaRuleHost, SerializesStateStridesAndGateKey)
{
    auto context = MakeContext(4, 128, 128, 129, 2);
    auto& state = context.inputTensorDesc_[4];
    state.hasStride_ = true;
    state.stride_.SetDimNum(4);
    state.stride_.SetStride(0, 131072);
    state.stride_.SetStride(1, 32768);
    state.stride_.SetStride(2, 128);
    state.stride_.SetStride(3, 1);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    EXPECT_EQ(info.tilingKey, 10);
    ASSERT_EQ(info.tilingDataSize, sizeof(ChunkData));
    const auto* data = reinterpret_cast<const ChunkData*>(info.tilingData.get());
    EXPECT_EQ(data->stateStride0, 131072);
    EXPECT_EQ(data->stateStride1, 32768);
    EXPECT_EQ(data->hasGamma, 1);
    EXPECT_FLOAT_EQ(data->scale, 0.125F);
    EXPECT_EQ(data->t, 129);
    EXPECT_EQ(data->chunkSize, 64);
}

TEST_P(ChunkGatedDeltaRuleHost, Fp32StateWithoutGateUsesDenseStrides)
{
    auto context = MakeContext(2, 64, 32);
    context.inputTensorDesc_.pop_back();
    context.inputTensorDesc_[4].dtype_ = DT_FLOAT;
    context.outputTensorDesc_[1].dtype_ = DT_FLOAT;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    EXPECT_EQ(info.tilingKey, 1);
    ASSERT_EQ(info.tilingDataSize, sizeof(ChunkData));
    const auto* data = reinterpret_cast<const ChunkData*>(info.tilingData.get());
    EXPECT_EQ(data->stateStride0, 4096);
    EXPECT_EQ(data->stateStride1, 2048);
    EXPECT_EQ(data->stateIsFp32, 1);
    EXPECT_EQ(data->hasGamma, 0);
}

TEST_P(ChunkGatedDeltaRuleHost, RejectsInvalidTensorContracts)
{
    auto context = MakeContext();
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    for (auto* tensors : {&context.inputTensorDesc_, &context.outputTensorDesc_}) {
        SCOPED_TRACE(tensors == &context.inputTensorDesc_ ? "input" : "output");
        for (size_t i = 0; i < tensors->size(); ++i) {
            SCOPED_TRACE(i);
            auto& tensor = tensors->at(i);
            const auto valid = tensor;
            tensor.dtype_ = DT_INT8;
            ExpectInvalid(context);
            tensor = valid;
            tensor.format_ = FORMAT_FRACTAL_NZ;
            ExpectInvalid(context);
            tensor = valid;
            tensor.shape_.MutableOriginShape().AppendDim(1);
            ExpectInvalid(context);
            tensor = valid;
            tensor.shape_.MutableOriginShape().SetDim(0, 3);
            ExpectInvalid(context);
            tensor = valid;
        }
    }
    context.outputTensorDesc_[1].dtype_ = DT_FLOAT;
    ExpectInvalid(context);
}

TEST_P(ChunkGatedDeltaRuleHost, RejectsInvalidDimensions)
{
    ExpectInvalid(MakeContext(65));
    ExpectInvalid(MakeContext(4, 129, 128));
    ExpectInvalid(MakeContext(4, 128, 129));
    auto context = MakeContext();
    auto& query = context.inputTensorDesc_[0].shape_.MutableOriginShape();
    query.SetDim(1, 65);
    ExpectInvalid(context);
    query.SetDim(1, 3);
    ExpectInvalid(context);
    query.SetDim(1, 1);
    for (auto index : {0, 2, 4}) {
        auto& shape = context.inputTensorDesc_[index].shape_.MutableOriginShape();
        const size_t firstAxis = index == 2 ? 1U : 0U; // Value supplies Nv and Dv.
        const size_t endAxis = index == 4 ? 1U : 3U;   // State supplies B.
        for (size_t axis = firstAxis; axis < endAxis; ++axis) {
            SCOPED_TRACE(index);
            SCOPED_TRACE(axis);
            const auto original = shape.GetDim(axis);
            shape.SetDim(axis, 0);
            ExpectInvalid(context);
            shape.SetDim(axis, original);
        }
    }
}

TEST_P(ChunkGatedDeltaRuleHost, RejectsMissingScaleAndShortTilingBuffer)
{
    auto context = MakeContext();
    context.tilingDataSize_ = sizeof(ChunkData) - 1;
    ExpectInvalid(context);
    context = MakeContext();
    context.attrs_.clear();
    ExpectInvalid(context);
}

TEST_P(ChunkGatedDeltaRuleHost, ChecksRegisteredTilingParseContext)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("ChunkGatedDeltaRule");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    platform.Init();
    const std::string soc = GetParam();
    const std::string arch = soc == "Ascend950" ? "3510" : (soc == "Ascend960DT" ? "9201" : "9202");
    std::map<std::string, std::string> version = {{"Short_SoC_version", soc}, {"NpuArch", arch}};
    platform.SetPlatformRes("version", version);
    auto holder = gert::OpTilingParseContextBuilder()
                      .OpName("ChunkGatedDeltaRule")
                      .OpType("ChunkGatedDeltaRule")
                      .IONum(7, 2)
                      .CompiledJson("{}")
                      .CompiledInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .Build();
    auto* context = reinterpret_cast<gert::KernelContext*>(holder.GetContext());
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->tiling_parse(context), ge::GRAPH_SUCCESS);
    // The builder requires a platform. Clear each slot on an otherwise valid context.
    ASSERT_NE(context->MutableInput(1), nullptr);
    context->MutableInput(1)->Set(nullptr, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_FAILED);
    context->MutableInput(1)->Set(&platform, nullptr);
    ASSERT_NE(context->GetOutput(0), nullptr);
    context->GetOutput(0)->Set(nullptr, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_FAILED);
    EXPECT_EQ(impl->tiling_parse(nullptr), ge::GRAPH_FAILED);
}

INSTANTIATE_TEST_SUITE_P(Ascend950, ChunkGatedDeltaRuleHost, testing::Values("Ascend950"));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, ChunkGatedDeltaRuleHost, testing::Values("Ascend960DT"));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, ChunkGatedDeltaRuleHost, testing::Values("Ascend960PR"));

class ChunkGatedDeltaRulePaired : public ChunkGatedDeltaRuleHost {};

TEST_P(ChunkGatedDeltaRulePaired, ChecksOneWaveSplitBoundary)
{
    // 64 available groups. Two slices per head fit up to and including 32 heads.
    struct Scenario {
        int64_t heads;
        int64_t dk;
        int64_t dv;
        size_t blocks;
        int64_t extraBytes;
    };
    const Scenario scenarios[] = {
        {32, 128, 128, 64, 4751360}, {33, 128, 128, 33, 0}, {32, 64, 128, 32, 0}, {32, 128, 64, 32, 0}};
    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(testing::PrintToString(scenario.heads));
        auto context = MakeContext(scenario.heads, scenario.dk, scenario.dv);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(ChunkData));
        const auto* data = reinterpret_cast<const ChunkData*>(info.tilingData.get());
        EXPECT_EQ(info.blockNum, scenario.blocks);
        EXPECT_EQ(data->interWorkspaceSz, scenario.extraBytes);
        EXPECT_EQ(data->stageWorkspaceSz, 0);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_EQ(info.workspaceSizes[0], 16 * 1024 * 1024 + scenario.extraBytes);
    }
}

TEST_P(ChunkGatedDeltaRulePaired, LimitsGroupsByTheSmallerCorePool)
{
    auto context = MakeContext(32, 128, 128, 129, 2);
    // More head tasks than either core pool. Launch one group per available pair.
    for (const auto* hardware :
         {R"({"hardware_info":{"CORE_NUM":32,"cube_core_cnt":32,"vector_core_cnt":16,"UB_SIZE":262144}})",
          R"({"hardware_info":{"CORE_NUM":16,"cube_core_cnt":16,"vector_core_cnt":32,"UB_SIZE":262144}})"}) {
        SCOPED_TRACE(hardware);
        context.socInfoString_ = hardware;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        EXPECT_EQ(info.blockNum, 16U);
        ASSERT_EQ(info.tilingDataSize, sizeof(ChunkData));
        const auto* data = reinterpret_cast<const ChunkData*>(info.tilingData.get());
        EXPECT_EQ(data->aiCoreNum, 16);
        EXPECT_EQ(data->interWorkspaceSz, 0);
    }
}

TEST_P(ChunkGatedDeltaRulePaired, RejectsByteAddressOverflow)
{
    // Element counts still fit signed int64. Multiplying by the element size does not.
    ExpectInvalid(MakeContext(1, 128, 128, int64_t{1} << 55));
    ExpectInvalid(MakeContext(2, 64, 128, int64_t{1} << 54));
    ExpectInvalid(MakeContext(1, 128, 128, 65, int64_t{1} << 48));
    ExpectInvalid(MakeContext(1, 1, 1, int64_t{1} << 61));
}

INSTANTIATE_TEST_SUITE_P(Ascend960DT, ChunkGatedDeltaRulePaired, testing::Values("Ascend960DT"));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, ChunkGatedDeltaRulePaired, testing::Values("Ascend960PR"));
} // namespace
