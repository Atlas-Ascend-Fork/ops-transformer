/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "base/registry/op_impl_space_registry_v2.h"
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"

class AddExampleInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AddExampleInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AddExampleInfershape TearDown" << std::endl;
    }
};

TEST_F(AddExampleInfershape, add_example_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "AddExample",
        {
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, -1, -1, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(AddExampleInfershape, RejectsMissingOutputShape)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("AddExample");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    gert::StorageShape shape;
    shape.MutableOriginShape() = gert::Shape({1, 2, 8, 16});
    shape.MutableStorageShape() = shape.GetOriginShape();
    gert::Tensor input(shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    gert::InferShapeContextFaker faker;
    faker.SetOpType("AddExample").NodeIoNum(2, 1).NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.InputTensors({&input, &input});
    auto holder = faker.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputShape(0), nullptr);
    ASSERT_NE(context->GetOutputShape(0), nullptr);
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0);
    ASSERT_NE(output, nullptr);
    output->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}
