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
#include <cstring>
#include "../../../../op_host/fia_tiling_info.h"
// ut 共享库中 checker 符号为隐藏可见性，此处直接包含实现文件以获得符号；
// gcov 按源文件路径归并覆盖率数据，不影响统计口径
#include "../../../../op_host/checkers/base_checker.cpp"
#include "../../../../op_host/checkers/common_checker.cpp"
#include "../../../../op_host/checkers/rope_checker.cpp"
#include "../../../../op_host/fia_tiling_info.cpp"

namespace optiling {
namespace {
constexpr const char* DIRECT_UT_OP_NAME = "FusedInferAttentionScoreDirectUT";

// 构造最小可用的非量化 FiaTilingInfo，用于直接调用 checker 的公开校验入口
struct DirectCheckerCase {
    gert::StorageShape queryShape;
    gert::StorageShape keyShape;
    gert::StorageShape valueShape;
    gert::StorageShape outShape;
    gert::CompileTimeTensorDesc queryDesc;
    gert::CompileTimeTensorDesc keyDesc;
    gert::CompileTimeTensorDesc valueDesc;
    gert::CompileTimeTensorDesc outDesc;

    FiaTilingInfo fiaInfo;
    char layOutBuf[16] = {0};

    DirectCheckerCase(std::initializer_list<int64_t> q, std::initializer_list<int64_t> k,
                      std::initializer_list<int64_t> v, std::initializer_list<int64_t> o)
        : queryShape(q, q),
          keyShape(k, k),
          valueShape(v, v),
          outShape(o, o)
    {
        (void)strncpy(layOutBuf, "BNSD", sizeof(layOutBuf) - 1);
        fiaInfo.opParamInfo.layOut = layOutBuf;
        queryDesc.SetDataType(ge::DT_FLOAT16);
        keyDesc.SetDataType(ge::DT_FLOAT16);
        valueDesc.SetDataType(ge::DT_FLOAT16);
        outDesc.SetDataType(ge::DT_FLOAT16);

        fiaInfo.opName = DIRECT_UT_OP_NAME;
        fiaInfo.socVersion = platform_ascendc::SocVersion::ASCEND950;
        fiaInfo.npuArch = Ops::Base::DAV_3510;
        fiaInfo.opParamInfo.query = {&queryDesc, &queryShape};
        fiaInfo.opParamInfo.key = {&keyDesc, &keyShape};
        fiaInfo.opParamInfo.value = {&valueDesc, &valueShape};
        fiaInfo.opParamInfo.attenOut = {&outDesc, &outShape};
        fiaInfo.bSize = 1;
        fiaInfo.n1Size = 16;
        fiaInfo.n2Size = 4;
        fiaInfo.s1Size = 3;
        fiaInfo.s2Size = 962;
        fiaInfo.qkHeadDim = 128;
        fiaInfo.vHeadDim = 128;
        fiaInfo.kvStorageMode = KvStorageMode::BATCH_CONTINUOUS;
    }
};
} // namespace

class FusedInferAttentionScoreCheckerDirectTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

// CheckAxis: S of key 为负数 (common_checker 623-626 行, 经 tiling 入口不可达的防御分支)
TEST_F(FusedInferAttentionScoreCheckerDirectTest, common_axis_s2_negative_failed)
{
    DirectCheckerCase c({1, 16, 3, 128}, {1, 4, 962, 128}, {1, 4, 962, 128}, {1, 16, 3, 128});
    c.fiaInfo.s2Size = -1;

    CommonChecker checker(false, false, false);
    ASSERT_EQ(checker.CheckMultiParaConsistency(c.fiaInfo), ge::GRAPH_FAILED);
}

// CheckAxis: Decode MLA 场景下 S of query 小于 1 (common_checker 670-672 行,
// 经 tiling 入口因 emptyTensorFlag 互斥而不可达)
TEST_F(FusedInferAttentionScoreCheckerDirectTest, common_axis_mla_s1_zero_failed)
{
    DirectCheckerCase c({1, 16, 0, 512}, {1, 1, 962, 512}, {1, 1, 962, 512}, {1, 16, 0, 512});
    c.fiaInfo.mlaMode = MlaMode::ROPE_SPLIT_D512;
    c.fiaInfo.n2Size = 1;
    c.fiaInfo.s1Size = 0;
    c.fiaInfo.qkHeadDim = 512;
    c.fiaInfo.vHeadDim = 512;

    CommonChecker checker(false, false, false);
    ASSERT_EQ(checker.CheckMultiParaConsistency(c.fiaInfo), ge::GRAPH_FAILED);
}

// CheckKeyNHVaild: BSH 布局下 H of key 不是 kvHeadNums 的整数倍 (common_checker 976 行,
// 经 tiling 入口因 parser 层 FiaTilingShape 前置校验同条件而不可达)
TEST_F(FusedInferAttentionScoreCheckerDirectTest, common_key_bsh_h_not_mult_kvh_failed)
{
    DirectCheckerCase c({1, 3, 2048}, {1, 962, 513}, {1, 962, 513}, {1, 3, 2048});
    c.fiaInfo.qLayout = FiaLayout::BSH;
    c.fiaInfo.kvLayout = FiaLayout::BSH;
    c.fiaInfo.outLayout = FiaLayout::BSH;
    (void)strncpy(c.layOutBuf, "BSH", sizeof(c.layOutBuf) - 1);

    CommonChecker checker(false, false, false);
    ASSERT_EQ(checker.CheckMultiParaConsistency(c.fiaInfo), ge::GRAPH_FAILED);
}

// CheckQSSize: Decode MLA 场景下 query 序列长度为 0 (rope_checker 509 行)
TEST_F(FusedInferAttentionScoreCheckerDirectTest, rope_qs_mla_s1_zero_failed)
{
    DirectCheckerCase c({1, 16, 0, 512}, {1, 1, 962, 512}, {1, 1, 962, 512}, {1, 16, 0, 512});
    c.fiaInfo.mlaMode = MlaMode::ROPE_SPLIT_D512;
    c.fiaInfo.ropeMode = RopeMode::ROPE_SPLIT;
    c.fiaInfo.n2Size = 1;
    c.fiaInfo.s1Size = 0;
    c.fiaInfo.qkHeadDim = 512;
    c.fiaInfo.vHeadDim = 512;
    c.fiaInfo.isMaxWorkspace = false;

    RopeChecker checker(true, false, false);
    ASSERT_EQ(checker.CheckCrossFeature(c.fiaInfo), ge::GRAPH_FAILED);
}

} // namespace optiling
