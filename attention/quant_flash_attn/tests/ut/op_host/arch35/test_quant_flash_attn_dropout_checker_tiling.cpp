/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Dropout checker 直调单测: dropout 仅支持 Ascend 950 系列产品, 置于当前目录随 Ascend 950 UT 构建编译。
// 覆盖 dropout_p 范围、seed/offset dtype/shape(单参数层)、p=0 时 seed/offset 必须缺省(存在性层)、
// 架构门控以及 dropout 与 PA/quant_mode 的组合约束(特性交叉层)。

#include <limits>

#include <gtest/gtest.h>
#include "../../../../op_host/checkers/qfa_dropout_checker.h"
#include "../../../../op_host/qfa_tiling_info.h"

namespace QuantFlashAttnUT {
namespace {
using namespace optiling::quant_flash_attn;

struct DropoutCheckerCase {
    QfaTilingInfo info;
    float dropoutP = 0.5f;
    gert::CompileTimeTensorDesc seedDesc;
    gert::CompileTimeTensorDesc offsetDesc;
    gert::StorageShape goodShape{{1}, {1}};
    gert::StorageShape badShape{{2}, {2}};
    gert::Tensor seedTensor;
    gert::Tensor offsetTensor;

    DropoutCheckerCase()
    {
        info.opName = "QuantFlashAttn";
        info.npuArch = NpuArch::DAV_3510;
        info.quantMode = QfaQuantMode::A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32;
        info.pageAttentionFlag = false;
        info.kvLayout = QfaLayout::BNSD;
        seedDesc.SetDataType(ge::DT_UINT64);
        offsetDesc.SetDataType(ge::DT_UINT64);
        seedDesc.SetOriginFormat(ge::FORMAT_ND);
        offsetDesc.SetOriginFormat(ge::FORMAT_ND);
        info.opParamInfo.dropoutP = &dropoutP;
        info.opParamInfo.seed = {&seedDesc, &seedTensor, &goodShape};
        info.opParamInfo.offset = {&offsetDesc, &offsetTensor, &goodShape};
        info.hasDrop = true;
        info.dropoutP = dropoutP;
    }
};
} // namespace

TEST(QuantFlashAttnDropoutChecker, ValidCasePasses)
{
    DropoutCheckerCase tc;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnDropoutChecker, InvalidDropoutPRangeFails)
{
    DropoutCheckerCase tc;
    tc.dropoutP = 1.0f;
    tc.info.dropoutP = tc.dropoutP;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, NanDropoutPFails)
{
    DropoutCheckerCase tc;
    tc.dropoutP = std::numeric_limits<float>::quiet_NaN();
    tc.info.dropoutP = tc.dropoutP;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, NegativeDropoutPFailsWhenDropoutOff)
{
    DropoutCheckerCase tc;
    tc.dropoutP = -0.5f;
    tc.info.hasDrop = false;
    tc.info.dropoutP = tc.dropoutP;
    tc.info.opParamInfo.seed = {nullptr, nullptr, nullptr};
    tc.info.opParamInfo.offset = {nullptr, nullptr, nullptr};
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, SeedDtypeFails)
{
    DropoutCheckerCase tc;
    tc.seedDesc.SetDataType(ge::DT_INT32);
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, OffsetShapeFails)
{
    DropoutCheckerCase tc;
    tc.info.opParamInfo.offset.shape = &tc.badShape;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, SeedPresentWhenDropoutOffFails)
{
    DropoutCheckerCase tc;
    tc.dropoutP = 0.0f;
    tc.info.hasDrop = false;
    tc.info.dropoutP = 0.0f;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, OffsetPresentWhenDropoutOffFails)
{
    DropoutCheckerCase tc;
    tc.dropoutP = 0.0f;
    tc.info.hasDrop = false;
    tc.info.dropoutP = 0.0f;
    tc.info.opParamInfo.seed = {nullptr, nullptr, nullptr};
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, DropoutOffSkipsExistenceAndFeature)
{
    DropoutCheckerCase tc;
    tc.dropoutP = 0.0f;
    tc.info.hasDrop = false;
    tc.info.dropoutP = 0.0f;
    tc.info.npuArch = NpuArch::DAV_2201;
    tc.info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
    tc.info.pageAttentionFlag = true;
    tc.info.kvLayout = QfaLayout::PA_BNBD;
    tc.info.opParamInfo.seed = {nullptr, nullptr, nullptr};
    tc.info.opParamInfo.offset = {nullptr, nullptr, nullptr};
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnDropoutChecker, DropoutOnUnsupportedArchFailsInFeature)
{
    DropoutCheckerCase tc;
    tc.info.npuArch = NpuArch::DAV_2201;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_PARAM_INVALID);
}

// Ascend 960DT 未实现 Dropout: 使用该产品合法量化模式时, 只要开启 dropout 就必须在特性层被拦截。
TEST(QuantFlashAttnDropoutChecker, DropoutOnAscend960DTFailsInFeature)
{
    for (const auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        SCOPED_TRACE(static_cast<uint32_t>(arch));
        DropoutCheckerCase tc;
        tc.info.npuArch = arch;
        tc.info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
        DropoutChecker checker;
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_PARAM_INVALID);
    }
}

// Ascend 960DT 保持默认 dropout_p=0 且不传 seed/offset 时, DropoutChecker 放行, 由该产品自身模板完成正常计算。
TEST(QuantFlashAttnDropoutChecker, DropoutOffOnAscend960DTPasses)
{
    for (const auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        SCOPED_TRACE(static_cast<uint32_t>(arch));
        DropoutCheckerCase tc;
        tc.dropoutP = 0.0f;
        tc.info.npuArch = arch;
        tc.info.dropoutP = 0.0f;
        tc.info.hasDrop = false;
        tc.info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
        tc.info.opParamInfo.seed = {nullptr, nullptr, nullptr};
        tc.info.opParamInfo.offset = {nullptr, nullptr, nullptr};
        DropoutChecker checker;
        EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
        EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_SUCCESS);
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    }
}

TEST(QuantFlashAttnDropoutChecker, DropoutWithPageAttentionFails)
{
    DropoutCheckerCase tc;
    tc.info.pageAttentionFlag = true;
    tc.info.kvLayout = QfaLayout::PA_BNBD;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, DropoutWithNonHif8QuantModeFails)
{
    DropoutCheckerCase tc;
    tc.info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, SeedNonNdFormatFails)
{
    DropoutCheckerCase tc;
    tc.seedDesc.SetOriginFormat(ge::FORMAT_FRACTAL_NZ);
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_PARAM_INVALID);
}

TEST(QuantFlashAttnDropoutChecker, EmptyPlaceholderRngIgnoredWhenDropoutOff)
{
    DropoutCheckerCase tc;
    tc.dropoutP = 0.0f;
    tc.info.hasDrop = false;
    tc.info.dropoutP = 0.0f;
    gert::StorageShape emptyShape{{0}, {0}};
    tc.info.opParamInfo.seed.shape = &emptyShape;
    tc.info.opParamInfo.offset.shape = &emptyShape;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnDropoutChecker, EmptyPlaceholderRngIgnoredWhenDropoutOn)
{
    DropoutCheckerCase tc;
    gert::StorageShape emptyShape{{0}, {0}};
    tc.info.opParamInfo.seed.shape = &emptyShape;
    tc.info.opParamInfo.offset.shape = &emptyShape;
    DropoutChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckParaExistence(tc.info), ge::GRAPH_SUCCESS);
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

} // namespace QuantFlashAttnUT
