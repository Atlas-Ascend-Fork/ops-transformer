/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_grouped_matmul_swiglu_quant_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infer_datatype_context_faker.h"

class GroupedMatmulSwigluQuantInferShape_TEST : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantInferShape_TEST SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "GroupedMatmulSwigluQuantInferShape_TEST TearDown" << std::endl;
    }
};

TEST_F(GroupedMatmulSwigluQuantInferShape_TEST, grouped_matmul_swiglu_quant_infershape_00)
{
    gert::InfershapeContextPara infershapeContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 4096}, {16, 256, 4096}}, ge::DT_INT8, ge::FORMAT_ND}, // weight
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},                          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND} // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 2048}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(GroupedMatmulSwigluQuantInferShape_TEST, grouped_matmul_swiglu_quant_infershape_01)
{
    gert::InfershapeContextPara infershapeContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 4096}, {16, 256, 4096}}, ge::DT_INT4, ge::FORMAT_ND}, // weight
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND} // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 2048}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(GroupedMatmulSwigluQuantInferShape_TEST, grouped_matmul_swiglu_quant_infershape_02)
{
    gert::InfershapeContextPara infershapeContextPara(
        "GroupedMatmulSwigluQuant",
        {
            {{{1024, 256}, {16, 256}}, ge::DT_INT8, ge::FORMAT_ND},           // x
            {{{16, 256, 4096}, {16, 256, 4096}}, ge::DT_INT4, ge::FORMAT_ND}, // weight
            {{{16, 4, 4096}, {16, 4, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},    // weightScale
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},                  // xscale
            {{{16, 4096}, {16, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND},          // weightAssistMatrix
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},                      // groupList
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND}, // y
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND} // yscale
        },
        {{"is_enable_weight_assistance_matri", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"dequant_mod", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 2048}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(GroupedMatmulSwigluQuantInferShape_TEST, infer_datatype_sets_int8_and_float)
{
    auto reg = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(reg, nullptr);
    auto impl = reg->GetOpImpl("GroupedMatmulSwigluQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    ge::DataType dtypes[6] = {ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT64};
    std::vector<void*> inputDtypes;
    for (auto& dtype : dtypes) {
        inputDtypes.push_back(&dtype);
    }
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("GroupedMatmulSwigluQuant")
                      .NodeIoNum(6, 2)
                      .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes(inputDtypes)
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}
