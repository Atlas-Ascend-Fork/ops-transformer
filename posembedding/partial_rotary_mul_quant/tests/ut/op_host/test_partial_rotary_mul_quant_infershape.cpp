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

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "base/registry/op_impl_space_registry_v2.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_case_executor.h"
#include "infer_shape_context_faker.h"

namespace {
using OpAttr = gert::InfershapeContextPara::OpAttr;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

std::vector<gert::InfershapeContextPara::TensorDescription> BuildInputs(const std::vector<int64_t>& xShape,
                                                                        ge::DataType dtype)
{
    return {
        {MakeStorageShape(xShape), dtype, ge::FORMAT_ND},
        {MakeStorageShape({1, 1, 1, 64}), dtype, ge::FORMAT_ND},
        {MakeStorageShape({1, 1, 1, 64}), dtype, ge::FORMAT_ND},
    };
}

std::vector<gert::InfershapeContextPara::TensorDescription> BuildOutputs()
{
    return {
        {{{}, {}}, Ops::Transformer::DT_HIFLOAT8, ge::FORMAT_ND},
        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
}

std::vector<OpAttr> BuildAttrs(int64_t yDtype)
{
    return {{"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(yDtype)}};
}

std::vector<std::pair<std::string, Ops::Transformer::AnyValue>> BuildDtypeAttrs(int64_t yDtype)
{
    return {{"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(yDtype)}};
}

void CheckInferDtype(int64_t yDtype, ge::DataType expectedYDtype, ge::DataType expectedYScaleDtype)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("PartialRotaryMulQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType fp16 = ge::DT_FLOAT16;
    ge::DataType yOut = ge::DT_UNDEFINED;
    ge::DataType yScaleOut = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("PartialRotaryMulQuant")
                      .IrInputNum(3)
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .NodeAttrs(BuildDtypeAttrs(yDtype))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&fp16, &fp16, &fp16})
                      .OutputDataTypes({&yOut, &yScaleOut})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), expectedYDtype);
    EXPECT_EQ(context->GetOutputDataType(1), expectedYScaleDtype);
}
} // namespace

class PartialRotaryMulQuantInferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "PartialRotaryMulQuantInferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "PartialRotaryMulQuantInferShape TearDown" << std::endl;
    }
};

TEST_F(PartialRotaryMulQuantInferShape, hif8_fp16_bsnd)
{
    const std::vector<int64_t> xShape = {2, 8, 4, 128};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), BuildOutputs(),
                                     BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {0}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif8_fp32_no_rope_slice_empty)
{
    const std::vector<int64_t> xShape = {1, 64, 2, 64};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT), BuildOutputs(),
                                     BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {0}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif8_bf16_dynamic_dims)
{
    const std::vector<int64_t> xShape = {-1, 8, 4, 64};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_BF16), BuildOutputs(),
                                     BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {0}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif8_unknown_rank)
{
    const std::vector<int64_t> xShape = {-2};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), BuildOutputs(),
                                     BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {0}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif4_fp16_scale_shape)
{
    const std::vector<int64_t> xShape = {2, 4, 8, 128};
    auto outputs = BuildOutputs();
    outputs[0] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    outputs[1] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), outputs,
                                     BuildAttrs(1));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {2, 4, 8, 2, 1}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif4_fp32_single_group)
{
    const std::vector<int64_t> xShape = {1, 2, 3, 64};
    auto outputs = BuildOutputs();
    outputs[0] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    outputs[1] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT), outputs,
                                     BuildAttrs(1));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {1, 2, 3, 1, 1}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif4_dynamic_last_dim)
{
    const std::vector<int64_t> xShape = {2, 4, 8, -1};
    auto outputs = BuildOutputs();
    outputs[0] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    outputs[1] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), outputs,
                                     BuildAttrs(1));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {2, 4, 8, -1, 1}});
}

TEST_F(PartialRotaryMulQuantInferShape, hif4_unknown_rank)
{
    const std::vector<int64_t> xShape = {-2};
    auto outputs = BuildOutputs();
    outputs[0] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    outputs[1] = {{{}, {}}, Ops::Transformer::DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), outputs,
                                     BuildAttrs(1));
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-2}, {-2}});
}

TEST_F(PartialRotaryMulQuantInferShape, invalid_y_dtype_failed)
{
    const std::vector<int64_t> xShape = {2, 8, 4, 128};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), BuildOutputs(),
                                     BuildAttrs(2));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PartialRotaryMulQuantInferShape, negative_y_dtype_failed)
{
    const std::vector<int64_t> xShape = {2, 8, 4, 128};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), BuildOutputs(),
                                     BuildAttrs(-1));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PartialRotaryMulQuantInferShape, missing_attrs_defaults_to_hif8)
{
    const std::vector<int64_t> xShape = {2, 8, 4, 128};
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs(xShape, ge::DT_FLOAT16), BuildOutputs());
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {xShape, {0}});
}

TEST_F(PartialRotaryMulQuantInferShape, missing_optional_inputs_failed)
{
    auto inputs = BuildInputs({2, 8, 4, 128}, ge::DT_FLOAT16);
    inputs.erase(inputs.begin() + 1, inputs.end());
    gert::InfershapeContextPara para("PartialRotaryMulQuant", inputs, BuildOutputs(), BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PartialRotaryMulQuantInferShape, missing_scale_output_failed)
{
    auto outputs = BuildOutputs();
    outputs.erase(outputs.begin() + 1, outputs.end());
    gert::InfershapeContextPara para("PartialRotaryMulQuant", BuildInputs({2, 8, 4, 128}, ge::DT_FLOAT16), outputs,
                                     BuildAttrs(0));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PartialRotaryMulQuantInferShape, infer_dtype_hif8)
{
    CheckInferDtype(0, Ops::Transformer::DT_HIFLOAT8, ge::DT_FLOAT);
}

TEST_F(PartialRotaryMulQuantInferShape, infer_dtype_hif4)
{
    CheckInferDtype(1, Ops::Transformer::DT_HIFLOAT4, Ops::Transformer::DT_HIFLOAT4_SCALE);
}

TEST_F(PartialRotaryMulQuantInferShape, infer_dtype_invalid_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("PartialRotaryMulQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType fp16 = ge::DT_FLOAT16;
    ge::DataType yOut = ge::DT_UNDEFINED;
    ge::DataType yScaleOut = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("PartialRotaryMulQuant")
                      .IrInputNum(3)
                      .NodeIoNum(3, 2)
                      .IrInstanceNum({1, 1, 1})
                      .NodeAttrs(BuildDtypeAttrs(2))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&fp16, &fp16, &fp16})
                      .OutputDataTypes({&yOut, &yScaleOut})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_FAILED);
}
