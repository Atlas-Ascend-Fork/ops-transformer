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
#include "base/registry/op_impl_space_registry_v2.h"
#include "infer_shape_case_executor.h"

namespace {
using Desc = gert::InfershapeContextPara::TensorDescription;

TEST(AttentionUpdateInference, NullShapeContextRejected)
{
    auto impl = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry()->GetOpImpl("AttentionUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
}

TEST(AttentionUpdateInference, ShapeInputsAndOutputs)
{
    const std::vector<Desc> outputs = {{{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}};
    const std::vector<Desc> validInputs = {{{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {{{8, 64}, {8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}};
    for (uint32_t count : {0U, 1U, 2U}) {
        std::vector<Desc> inputs(validInputs.begin(), validInputs.begin() + count);
        gert::InfershapeContextPara para("AttentionUpdate", inputs, outputs);
        if (count == 2) {
            ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{8, 64}, {8}});
        } else {
            ExecuteTestCase(para, ge::GRAPH_FAILED);
        }
    }
}

TEST(AttentionUpdateInference, MissingOutputShapeRejected)
{
    const std::vector<Desc> inputs = {{{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                      {{{8, 64}, {8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND}};
    for (uint32_t count : {0U, 1U}) {
        std::vector<Desc> outputs(count, {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND});
        gert::InfershapeContextPara para("AttentionUpdate", inputs, outputs);
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    }
}
} // namespace
