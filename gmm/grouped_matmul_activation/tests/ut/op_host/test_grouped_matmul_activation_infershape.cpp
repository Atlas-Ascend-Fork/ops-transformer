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
#include "gmm_csv_ge_parse_utils.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_case_executor.h"

namespace {

template <typename AttrT>
std::vector<AttrT> MakeAttrs(bool transposeWeight)
{
    using Value = Ops::Transformer::AnyValue;
    return {
        {"dequant_mode", Value::CreateFrom<int64_t>(2)},
        {"dequant_dtype", Value::CreateFrom<int64_t>(0)},
        {"act_type", Value::CreateFrom<std::string>("swiglu")},
        {"group_list_type", Value::CreateFrom<int64_t>(0)},
        {"tuning_config", Value::CreateFrom<std::vector<int64_t>>({})},
        {"swiglu_mode", Value::CreateFrom<int64_t>(2)},
        {"clamp_limit", Value::CreateFrom<float>(7.0F)},
        {"glu_alpha", Value::CreateFrom<float>(1.702F)},
        {"glu_bias", Value::CreateFrom<float>(1.0F)},
        {"transpose_weight", Value::CreateFrom<bool>(transposeWeight)},
    };
}

gert::InfershapeContextPara MakeInferShapePara(const std::vector<int64_t>& xShape,
                                               const std::vector<int64_t>& weightScaleShape, bool transposeWeight)
{
    using Desc = gert::InfershapeContextPara::TensorDescription;
    auto mk = [](const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format fmt = ge::FORMAT_ND) {
        return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, fmt);
    };
    const std::vector<int64_t> weightShape =
        transposeWeight ? std::vector<int64_t>{1, 256, 128} : std::vector<int64_t>{1, 128, 256};
    return gert::InfershapeContextPara(
        "GroupedMatmulActivation",
        {mk(xShape, ge::DT_FLOAT4_E2M1), mk({xShape.empty() ? 32 : xShape[0], 2, 2}, ge::DT_FLOAT8_E8M0),
         mk({1}, ge::DT_INT64), mk(weightShape, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ),
         mk(weightScaleShape, ge::DT_FLOAT8_E8M0), mk({0}, ge::DT_BF16)},
        {mk({0, 0}, ge::DT_BF16)}, MakeAttrs<gert::InfershapeContextPara::OpAttr>(transposeWeight), {1, 1, 1, 1, 1, 1},
        {1});
}

TEST(GroupedMatmulActivationInfershape, ValidNonTransposeAndTranspose)
{
    auto paraNoTrans = MakeInferShapePara({32, 128}, {1, 2, 256, 2}, false);
    ExecuteTestCase(paraNoTrans, ge::GRAPH_SUCCESS, {{32, 128}});

    auto paraTrans = MakeInferShapePara({32, 128}, {1, 256, 2, 2}, true);
    ExecuteTestCase(paraTrans, ge::GRAPH_SUCCESS, {{32, 128}});
}

TEST(GroupedMatmulActivationInfershape, DynamicNDim)
{
    auto paraDyn = MakeInferShapePara({-1, 128}, {1, 2, -1, 2}, false);
    ExecuteTestCase(paraDyn, ge::GRAPH_SUCCESS, {{-1, -1}});
}

TEST(GroupedMatmulActivationInfershape, InvalidInputDimsAndNAlignment)
{
    auto badXDim = MakeInferShapePara({32, 128, 1}, {1, 2, 256, 2}, false);
    ExecuteTestCase(badXDim, ge::GRAPH_FAILED, {});

    auto badScaleDim = MakeInferShapePara({32, 128}, {1, 2, 256}, false);
    ExecuteTestCase(badScaleDim, ge::GRAPH_FAILED, {});

    auto badNAlign = MakeInferShapePara({32, 128}, {1, 2, 64, 2}, false);
    ExecuteTestCase(badNAlign, ge::GRAPH_FAILED, {});

    auto badNZero = MakeInferShapePara({32, 128}, {1, 2, 0, 2}, false);
    ExecuteTestCase(badNZero, ge::GRAPH_FAILED, {});
}

TEST(GroupedMatmulActivationInfershape, InferDataTypeSetsBf16)
{
    auto reg = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(reg, nullptr);
    auto impl = reg->GetOpImpl("GroupedMatmulActivation");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType inDtypes[6] = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT8_E8M0, ge::DT_INT64,
                                ge::DT_FLOAT4_E2M1, ge::DT_FLOAT8_E8M0, ge::DT_BF16};
    std::vector<void*> iv;
    for (auto& d : inDtypes) {
        iv.push_back(&d);
    }
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("GroupedMatmulActivation")
                      .NodeIoNum(6, 1)
                      .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes(iv)
                      .NodeAttrs(MakeAttrs<std::pair<std::string, Ops::Transformer::AnyValue>>(false))
                      .Build();
    auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(impl->infer_datatype(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetOutputDataType(0), ge::DT_BF16);
}

} // namespace
