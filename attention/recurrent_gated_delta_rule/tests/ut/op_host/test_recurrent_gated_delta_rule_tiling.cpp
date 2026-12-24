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
 * \file test_grouped_matmul_finalize_routing.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "../../../op_host/recurrent_gated_delta_rule_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;
using namespace optiling;

class RecurrentGatedDeltaRuleTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        // std::cout << "RecurrentGatedDeltaRuleTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        // std::cout << "RecurrentGatedDeltaRuleTilingTest TearDown" << std::endl;
    }
};

TEST_F(RecurrentGatedDeltaRuleTilingTest, Test0)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608}; // aivNum, ubSize

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape gkShape = {{}, {}};
    gert::StorageShape accTokensShape = {{b}, {b}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},

                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 0UL;

    TilingInfo tilingInfo;
    ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    constexpr uint32_t expectedPlatformAivNum = 64;
    EXPECT_EQ(tilingInfo.blockNum, expectedPlatformAivNum);
    auto tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->vectorCoreNum, expectedPlatformAivNum);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, SmallBatchHeadUsesEffectiveCoreNum)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608}; // aivNum, ubSize

    int t = 4;
    int nk = 4;
    int dk = 32;
    int nv = 8;
    int dv = 32;
    int sBlockNum = 4;
    int b = 2;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    TilingInfo tilingInfo;
    ExecuteTiling(tilingContextPara, tilingInfo);
    uint32_t expectedCoreNum = static_cast<uint32_t>(b * nv);
    EXPECT_EQ(tilingInfo.blockNum, expectedCoreNum);
    auto tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->vectorCoreNum, expectedCoreNum);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, Test1)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {40, 196608}; // aivNum、ubSize

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape stateOutShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateOutShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    int64_t expectTilingKey = 1UL;

    TilingInfo tilingInfo;
    ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, WithGkInput)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape gkShape = {{t, nv, dk}, {t, nv, dk}};
    gert::StorageShape emptyShape = {{}, {}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {gkShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {emptyShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0UL);
    auto tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->hasGama, 1U);
    EXPECT_EQ(tilingData->hasGamaK, 1U);
    EXPECT_EQ(tilingData->hasAcceptedTokens, 0U);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, WithNumAcceptedTokens)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape emptyShape = {{}, {}};
    gert::StorageShape accTokensShape = {{b}, {b}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {emptyShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {accTokensShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0UL);
    auto tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->hasGama, 1U);
    EXPECT_EQ(tilingData->hasGamaK, 0U);
    EXPECT_EQ(tilingData->hasAcceptedTokens, 1U);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, WithGkAndNumAcceptedTokens)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape gkShape = {{t, nv, dk}, {t, nv, dk}};
    gert::StorageShape accTokensShape = {{b}, {b}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {gkShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {accTokensShape, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0UL);
    auto tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->hasGama, 1U);
    EXPECT_EQ(tilingData->hasGamaK, 1U);
    EXPECT_EQ(tilingData->hasAcceptedTokens, 1U);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, InvalidFormatNZ)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_FRACTAL_NZ},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, InvalidDtype)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_INT8, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, InvalidDim)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = 128;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk}, {t, nk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(RecurrentGatedDeltaRuleTilingTest, InvalidNegativeDim)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileinfo = {48, 196608};

    int t = -1;
    int nk = 4;
    int dk = 8;
    int nv = 128;
    int dv = 128;
    int sBlockNum = 128;
    int b = 64;

    gert::StorageShape queryShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape keyShape = {{t, nk, dk}, {t, nk, dk}};
    gert::StorageShape valueShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape betaShape = {{t, nv}, {t, nv}};
    gert::StorageShape stateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};
    gert::StorageShape seqLengthsShape = {{b}, {b}};
    gert::StorageShape ssmStateIndicesShape = {{t}, {t}};
    gert::StorageShape gShape = {{t, nv}, {t, nv}};
    gert::StorageShape outShape = {{t, nv, dv}, {t, nv, dv}};
    gert::StorageShape finalStateShape = {{sBlockNum, nv, dv, dk}, {sBlockNum, nv, dv, dk}};

    gert::TilingContextPara tilingContextPara("RecurrentGatedDeltaRule",
                                              {
                                                  {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {stateShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {finalStateShape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0)},
                                              },
                                              &compileinfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

namespace {
using RecurrentContext = gert::TilingContextPara;

class RecurrentGatedDeltaRuleHost : public testing::TestWithParam<const char*> {
protected:
    RecurrentGatedDeltaRuleCompileInfo compileInfo{64, 262144};

    RecurrentContext MakeContext(DataType stateType = DT_FLOAT)
    {
        gert::StorageShape qk = {{4, 2, 64}, {4, 2, 64}};
        gert::StorageShape value = {{4, 4, 32}, {4, 4, 32}};
        gert::StorageShape gate = {{4, 4}, {4, 4}};
        gert::StorageShape state = {{6, 4, 32, 64}, {6, 4, 32, 64}};
        return RecurrentContext("RecurrentGatedDeltaRule",
                                {{qk, DT_BF16, FORMAT_ND},
                                 {qk, DT_BF16, FORMAT_ND},
                                 {value, DT_BF16, FORMAT_ND},
                                 {gate, DT_BF16, FORMAT_ND},
                                 {state, stateType, FORMAT_ND},
                                 {{{2}, {2}}, DT_INT32, FORMAT_ND},
                                 {{{4}, {4}}, DT_INT32, FORMAT_ND},
                                 {gate, DT_FLOAT, FORMAT_ND},
                                 {{{4, 4, 64}, {4, 4, 64}}, DT_FLOAT, FORMAT_ND},
                                 {{{2}, {2}}, DT_INT32, FORMAT_ND}},
                                {{value, DT_BF16, FORMAT_ND}, {state, stateType, FORMAT_ND}},
                                {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.125F)}}, &compileInfo,
                                GetParam());
    }

    void SetStateStride(RecurrentContext& context, int64_t row, int64_t column)
    {
        auto& state = context.inputTensorDesc_[4];
        state.hasStride_ = true;
        state.stride_.SetDimNum(4);
        state.stride_.SetStride(0, 8448);
        state.stride_.SetStride(1, 2112);
        state.stride_.SetStride(2, row);
        state.stride_.SetStride(3, column);
    }

    void ExpectInvalid(const RecurrentContext& context)
    {
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(context, info));
    }
};

TEST_P(RecurrentGatedDeltaRuleHost, LimitsCoresToBatchHeadsAndPreservesPaddedState)
{
    auto context = MakeContext();
    SetStateStride(context, 64, 1);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    EXPECT_EQ(info.tilingKey, 1);
    EXPECT_EQ(info.blockNum, 8U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 16 * 1024 * 1024);
    ASSERT_EQ(info.tilingDataSize, sizeof(RecurrentGatedDeltaRuleTilingData));
    const auto* data = reinterpret_cast<const RecurrentGatedDeltaRuleTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->stateStride0, 8448U);
    EXPECT_EQ(data->stateStride1, 2112U);
    EXPECT_EQ(data->sBlockNum, 6U);
    EXPECT_EQ(data->vStep, 32U);
    EXPECT_FLOAT_EQ(data->scale, 0.125F);
}

TEST_P(RecurrentGatedDeltaRuleHost, EncodesIndependentOptionalInputFlags)
{
    for (unsigned int mask = 0; mask < 8; ++mask) {
        SCOPED_TRACE(mask);
        auto context = MakeContext(DT_BF16);
        context.coreNum_ = 4;
        for (size_t bit = 0; bit < 3; ++bit) {
            if ((mask & (1U << bit)) == 0) {
                context.inputTensorDesc_[7 + bit].shape_ = {{}, {}};
            }
        }
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        EXPECT_EQ(info.tilingKey, 0);
        EXPECT_EQ(info.blockNum, 4U);
        ASSERT_EQ(info.tilingDataSize, sizeof(RecurrentGatedDeltaRuleTilingData));
        const auto* data = reinterpret_cast<const RecurrentGatedDeltaRuleTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->hasGama, mask & 1U);
        EXPECT_EQ(data->hasGamaK, (mask >> 1) & 1U);
        EXPECT_EQ(data->hasAcceptedTokens, (mask >> 2) & 1U);
        EXPECT_EQ(data->stateStride0, 8192U);
        EXPECT_EQ(data->stateStride1, 2048U);
    }
}

TEST_P(RecurrentGatedDeltaRuleHost, RejectsNonDenseInnerStateAxes)
{
    auto context = MakeContext();
    SetStateStride(context, 65, 1);
    ExpectInvalid(context);
    SetStateStride(context, 64, 2);
    ExpectInvalid(context);
}

TEST_P(RecurrentGatedDeltaRuleHost, RejectsBadRankDtypeAndFormat)
{
    auto context = MakeContext();
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    for (size_t i = 0; i < context.inputTensorDesc_.size(); ++i) {
        SCOPED_TRACE(i);
        auto& tensor = context.inputTensorDesc_[i];
        const auto valid = tensor;
        tensor.dtype_ = DT_INT8;
        ExpectInvalid(context);
        tensor = valid;
        tensor.shape_.MutableStorageShape().AppendDim(1);
        ExpectInvalid(context);
        tensor = valid;
        if (i != 3) { // beta has no format check in AnalyzeFormat.
            tensor.format_ = FORMAT_FRACTAL_NZ;
            ExpectInvalid(context);
            tensor = valid;
        }
    }
    auto& out = context.outputTensorDesc_[0];
    out.dtype_ = DT_FLOAT;
    ExpectInvalid(context);
    out.dtype_ = DT_BF16;
    out.shape_.MutableStorageShape().AppendDim(1);
    ExpectInvalid(context);
}

TEST_P(RecurrentGatedDeltaRuleHost, RejectsMismatchedExtents)
{
    auto context = MakeContext();
    for (size_t index : {1, 2, 3, 4, 6, 7, 8, 9}) {
        SCOPED_TRACE(index);
        auto& shape = context.inputTensorDesc_[index].shape_.MutableStorageShape();
        const auto original = shape.GetDim(0);
        shape.SetDim(0, 3);
        ExpectInvalid(context);
        shape.SetDim(0, original);
    }
    context.inputTensorDesc_[4].shape_.MutableStorageShape().SetDim(3, 32);
    ExpectInvalid(context);
    context = MakeContext();
    context.outputTensorDesc_[0].shape_.MutableStorageShape().SetDim(2, 64);
    ExpectInvalid(context);
}

TEST_P(RecurrentGatedDeltaRuleHost, RejectsInvalidDimensionsAndGroups)
{
    auto context = MakeContext();
    for (auto index : {0, 2, 5}) {
        auto& shape = context.inputTensorDesc_[index].shape_.MutableStorageShape();
        for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
            SCOPED_TRACE(index);
            SCOPED_TRACE(axis);
            const auto original = shape.GetDim(axis);
            shape.SetDim(axis, 0);
            ExpectInvalid(context);
            if (axis != 0) {
                shape.SetDim(axis, axis == 1 ? 257 : 513);
                ExpectInvalid(context);
            }
            shape.SetDim(axis, original);
        }
    }
    context.inputTensorDesc_[2].shape_.MutableStorageShape().SetDim(1, 3);
    ExpectInvalid(context);
}

TEST_P(RecurrentGatedDeltaRuleHost, RejectsInsufficientUbAndTilingCapacity)
{
    auto context = MakeContext();
    context.ubSize_ = 4096;
    ExpectInvalid(context);
    context = MakeContext();
    context.tilingDataSize_ = sizeof(RecurrentGatedDeltaRuleTilingData) - 1;
    ExpectInvalid(context);
}

TEST_P(RecurrentGatedDeltaRuleHost, ChecksRegisteredTilingParseContext)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("RecurrentGatedDeltaRule");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    platform.Init();
    const std::string soc = GetParam();
    const std::string arch = soc == "Ascend950" ? "3510" : (soc == "Ascend960DT" ? "9201" : "9202");
    std::map<std::string, std::string> version = {{"Short_SoC_version", soc}, {"NpuArch", arch}};
    platform.SetPlatformRes("version", version);
    auto holder = gert::OpTilingParseContextBuilder()
                      .OpName("RecurrentGatedDeltaRule")
                      .OpType("RecurrentGatedDeltaRule")
                      .IONum(10, 2)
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

INSTANTIATE_TEST_SUITE_P(Ascend950, RecurrentGatedDeltaRuleHost, testing::Values("Ascend950"));
INSTANTIATE_TEST_SUITE_P(Ascend960DT, RecurrentGatedDeltaRuleHost, testing::Values("Ascend960DT"));
INSTANTIATE_TEST_SUITE_P(Ascend960PR, RecurrentGatedDeltaRuleHost, testing::Values("Ascend960PR"));
} // namespace
