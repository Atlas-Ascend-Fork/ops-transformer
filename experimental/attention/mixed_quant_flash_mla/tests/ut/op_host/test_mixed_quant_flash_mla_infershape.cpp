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
#include <vector>

#include "base/registry/op_impl_space_registry_v2.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_case_executor.h"
#include "infer_shape_context_faker.h"

namespace {
const std::string kOpName = "MixedQuantFlashMla";
constexpr int64_t kTokensQ = 16;
constexpr int64_t kNumHeads = 12;
constexpr int64_t kHeadDimQk = 576;
constexpr int64_t kHeadDimV = 512;
constexpr int64_t kPages = 8;
constexpr int64_t kPageSize = 128;

// Attr order must match the declarations in mixed_quant_flash_mla_def.cpp.
std::vector<gert::InfershapeContextPara::OpAttr> MakeAttrs(bool returnSoftmaxLse, const std::string& layoutQ = "TND")
{
    using Ops::Transformer::AnyValue;
    return {
        {"quant_compute_mode", AnyValue::CreateFrom<int64_t>(3)},
        {"softmax_scale", AnyValue::CreateFrom<float>(0.07216878364870322f)},
        {"mask_mode", AnyValue::CreateFrom<int64_t>(0)},
        {"max_seqlen_q", AnyValue::CreateFrom<int64_t>(8)},
        {"max_seqlen_kv", AnyValue::CreateFrom<int64_t>(32768)},
        {"head_dim_v", AnyValue::CreateFrom<int64_t>(kHeadDimV)},
        {"layout_q", AnyValue::CreateFrom<std::string>(layoutQ)},
        {"layout_kv", AnyValue::CreateFrom<std::string>("PA_BNBD")},
        {"layout_out", AnyValue::CreateFrom<std::string>("TND")},
        {"return_softmax_lse", AnyValue::CreateFrom<bool>(returnSoftmaxLse)},
    };
}

std::vector<gert::InfershapeContextPara::TensorDescription> MakeInputs()
{
    return {
        {{{kTokensQ, kNumHeads, kHeadDimQk}, {kTokensQ, kNumHeads, kHeadDimQk}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{kPages, 1, kPageSize, 256}, {kPages, 1, kPageSize, 256}}, ge::DT_UINT8, ge::FORMAT_ND},
        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{kPages, 1, kPageSize, 16}, {kPages, 1, kPageSize, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{1, 2}, {1, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{kPages, 1, kPageSize, 64}, {kPages, 1, kPageSize, 64}}, ge::DT_BF16, ge::FORMAT_ND},
    };
}

std::vector<gert::InfershapeContextPara::TensorDescription> MakeOutputs(bool withSoftmaxLseSlot)
{
    std::vector<gert::InfershapeContextPara::TensorDescription> outputs = {
        {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}, // attn_out
    };
    if (withSoftmaxLseSlot) {
        outputs.push_back({{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}); // softmax_lse
    }
    return outputs;
}
} // namespace

TEST(MixedQuantFlashMlaInferShapeTest, TndReturnSoftmaxLseTrue)
{
    gert::InfershapeContextPara para(kOpName, MakeInputs(), MakeOutputs(true), MakeAttrs(true));
    std::vector<std::vector<int64_t>> expect = {{kTokensQ, kNumHeads, kHeadDimV}, {kNumHeads, kTokensQ}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

TEST(MixedQuantFlashMlaInferShapeTest, TndReturnSoftmaxLseFalse)
{
    gert::InfershapeContextPara para(kOpName, MakeInputs(), MakeOutputs(true), MakeAttrs(false));
    std::vector<std::vector<int64_t>> expect = {{kTokensQ, kNumHeads, kHeadDimV}, {0}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expect);
}

TEST(MixedQuantFlashMlaInferShapeTest, RejectNonTndLayout)
{
    gert::InfershapeContextPara para(kOpName, MakeInputs(), MakeOutputs(true), MakeAttrs(true, "BSND"));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// Regression: a missing second output slot (softmax_lse) must fail InferShape instead of being silently skipped.
TEST(MixedQuantFlashMlaInferShapeTest, MissingSecondOutputSlotFails)
{
    gert::InfershapeContextPara para(kOpName, MakeInputs(), MakeOutputs(false), MakeAttrs(true));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST(MixedQuantFlashMlaInferDataTypeTest, SetsAttentionOutBf16AndLseFloat)
{
    ge::DataType out0 = ge::DT_UNDEFINED;
    ge::DataType out1 = ge::DT_UNDEFINED;
    auto holder =
        gert::InferDataTypeContextFaker().SetOpType(kOpName).NodeIoNum(12, 2).OutputDataTypes({&out0, &out1}).Build();
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto impl = spaceRegistry->GetOpImpl(kOpName.c_str());
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// Regression: a missing second output slot must propagate the SetOutputDataType failure from InferDataType.
TEST(MixedQuantFlashMlaInferDataTypeTest, MissingSecondOutputSlotFails)
{
    ge::DataType out0 = ge::DT_UNDEFINED;
    auto holder =
        gert::InferDataTypeContextFaker().SetOpType(kOpName).NodeIoNum(12, 1).OutputDataTypes({&out0}).Build();
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto impl = spaceRegistry->GetOpImpl(kOpName.c_str());
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_NE(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
}
