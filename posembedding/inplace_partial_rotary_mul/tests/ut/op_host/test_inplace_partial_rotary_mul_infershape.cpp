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
#include <vector>
#include "infer_shape_case_executor.h"
#include "infer_datatype_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"

TEST(InplacePartialRotaryMulInferShape, preserves_known_and_dynamic_shapes)
{
    for (const auto& shape : std::vector<std::vector<int64_t>>{{2, 4, 8, 128}, {-1, 4, 8, 128}, {-2}}) {
        gert::StorageShape inputShape;
        for (auto dim : shape) {
            inputShape.MutableOriginShape().AppendDim(dim);
            inputShape.MutableStorageShape().AppendDim(dim);
        }
        gert::InfershapeContextPara context(
            "InplacePartialRotaryMul",
            {{inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
             {{{1, 1, 1, 128}, {1, 1, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
             {{{1, 1, 1, 128}, {1, 1, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{"rotary_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
             {"partial_slice", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>({0, 128})}});
        ExecuteTestCase(context, ge::GRAPH_SUCCESS, {shape});
    }
}

TEST(InplacePartialRotaryMulInferShape, output_dtype_follows_x)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("InplacePartialRotaryMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        ge::DataType input = dtype;
        ge::DataType output = ge::DT_UNDEFINED;
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(3)
                          .NodeIoNum(3, 1)
                          .IrInstanceNum({1, 1, 1})
                          .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .InputDataTypes({&input, &input, &input})
                          .OutputDataTypes({&output})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}
