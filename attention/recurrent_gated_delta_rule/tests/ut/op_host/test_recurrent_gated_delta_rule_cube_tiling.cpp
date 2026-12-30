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

#include "../../../op_host/recurrent_gated_delta_rule_tiling.h"
#include "tiling_case_executor.h"

using namespace ge;
using namespace optiling;

namespace {
gert::TilingContextPara MakeCubeContext(ge::DataType stateDtype, uint32_t b, uint32_t t, uint32_t nk, uint32_t nv,
                                        uint32_t dk, uint32_t dv, uint32_t sBlockNum,
                                        optiling::RecurrentGatedDeltaRuleCompileInfo* compileInfo,
                                        const std::string& socVersion = "Ascend910B")
{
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
    return gert::TilingContextPara("RecurrentGatedDeltaRule",
                                   {
                                       {queryShape, ge::DT_BF16, ge::FORMAT_ND},
                                       {keyShape, ge::DT_BF16, ge::FORMAT_ND},
                                       {valueShape, ge::DT_BF16, ge::FORMAT_ND},
                                       {betaShape, ge::DT_BF16, ge::FORMAT_ND},
                                       {stateShape, stateDtype, ge::FORMAT_ND},
                                       {seqLengthsShape, ge::DT_INT32, ge::FORMAT_ND},
                                       {ssmStateIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                       {gShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                   },
                                   {
                                       {outShape, ge::DT_BF16, ge::FORMAT_ND},
                                       {finalStateShape, stateDtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {"sacle_value", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                   },
                                   compileInfo, socVersion);
}

void CheckCubeTiling(ge::DataType stateDtype, uint64_t expectKey, uint32_t b, uint32_t nv)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileInfo = {64, 196608}; // aivNum, ubSize
    const uint32_t t = 32;
    const uint32_t nk = 2;
    const uint32_t dk = 128;
    const uint32_t dv = 128;
    const uint32_t sBlockNum = 128;
    auto para = MakeCubeContext(stateDtype, b, t, nk, nv, dk, dv, sBlockNum, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectKey);
    const uint32_t totalTasks = b * nv;
    EXPECT_GT(tilingInfo.blockNum, 0U);
    EXPECT_LE(tilingInfo.blockNum, totalTasks);
    auto* tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->cubePath, 1U);
    EXPECT_EQ(tilingData->cubeGroupNum, static_cast<uint32_t>(tilingInfo.blockNum));
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(static_cast<uint64_t>(tilingInfo.workspaceSizes[0]),
              16777216ULL + static_cast<uint64_t>(tilingData->cubeGroupNum) * 92160ULL);
    EXPECT_EQ(tilingData->matmulTilingCube.baseM, 16);
    EXPECT_EQ(tilingData->matmulTilingCube.baseN, 128);
    EXPECT_EQ(tilingData->matmulTilingCube.baseK, 128);
    EXPECT_EQ(tilingData->matmulTilingCube.dbL0C, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.stepKa, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.stepKb, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.depthA1, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.depthB1, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.stepM, 1);
    EXPECT_EQ(tilingData->matmulTilingCube.stepN, 1);
}
} // namespace

TEST(RecurrentGatedDeltaRuleCubeTilingTest, Bf16StateUsesCubePath)
{
    CheckCubeTiling(ge::DT_BF16, 2UL, 8, 6);
}

TEST(RecurrentGatedDeltaRuleCubeTilingTest, Fp32StateUsesCubePath)
{
    CheckCubeTiling(ge::DT_FLOAT, 3UL, 8, 6);
}

TEST(RecurrentGatedDeltaRuleCubeTilingTest, A3SocFallsBackToAivPath)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileInfo = {48, 196608};
    auto para = MakeCubeContext(ge::DT_FLOAT, 8, 32, 2, 6, 128, 128, 128, &compileInfo, "Ascend910_93");
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 1UL);
    auto* tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->cubePath, 0U);
    EXPECT_EQ(tilingData->cubeGroupNum, 0U);
}

TEST(RecurrentGatedDeltaRuleCubeTilingTest, IneligibleShapeFallsBackToAivPath)
{
    optiling::RecurrentGatedDeltaRuleCompileInfo compileInfo = {64, 196608};
    auto para = MakeCubeContext(ge::DT_FLOAT, 2, 8, 2, 32, 128, 128, 16, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 1UL);
    auto* tilingData = reinterpret_cast<RecurrentGatedDeltaRuleTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->cubePath, 0U);
    EXPECT_EQ(tilingData->cubeGroupNum, 0U);
}
