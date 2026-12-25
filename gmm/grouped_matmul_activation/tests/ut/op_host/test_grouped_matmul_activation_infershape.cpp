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

gert::InfershapeContextPara::TensorDescription MakeTensorDesc(const std::vector<int64_t>& shape, ge::DataType dtype,
                                                              ge::Format format = ge::FORMAT_ND)
{
    return {ops::ut::MakeGertStorageShape(shape, shape), dtype, format};
}

gert::InfershapeContextPara MakeInferShapePara(const std::vector<int64_t>& xShape,
                                               const std::vector<int64_t>& weightScaleShape, bool transposeWeight)
{
    const std::vector<int64_t> weightShape =
        transposeWeight ? std::vector<int64_t>{1, 256, 128} : std::vector<int64_t>{1, 128, 256};
    return gert::InfershapeContextPara(
        "GroupedMatmulActivation",
        {MakeTensorDesc(xShape, ge::DT_FLOAT4_E2M1),
         MakeTensorDesc({xShape.empty() ? 32 : xShape[0], 2, 2}, ge::DT_FLOAT8_E8M0), MakeTensorDesc({1}, ge::DT_INT64),
         MakeTensorDesc(weightShape, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ),
         MakeTensorDesc(weightScaleShape, ge::DT_FLOAT8_E8M0), MakeTensorDesc({0}, ge::DT_BF16)},
        {MakeTensorDesc({0, 0}, ge::DT_BF16)}, MakeAttrs<gert::InfershapeContextPara::OpAttr>(transposeWeight),
        {1, 1, 1, 1, 1, 1}, {1});
}

gert::InfershapeContextPara MakeNdInferShapePara(ge::DataType dtype, const std::vector<int64_t>& xShape,
                                                 const std::vector<int64_t>& weightShape, bool transposeWeight = false)
{
    // ND uses zero-length scale placeholders. Only the weight carries the logical N.
    return gert::InfershapeContextPara(
        "GroupedMatmulActivation",
        {MakeTensorDesc(xShape, dtype), MakeTensorDesc({0}, ge::DT_FLOAT8_E8M0), MakeTensorDesc({3}, ge::DT_INT64),
         MakeTensorDesc(weightShape, dtype), MakeTensorDesc({0}, ge::DT_FLOAT8_E8M0), MakeTensorDesc({0}, ge::DT_BF16)},
        {MakeTensorDesc({0, 0}, dtype)}, MakeAttrs<gert::InfershapeContextPara::OpAttr>(transposeWeight),
        {1, 1, 1, 1, 1, 1}, {1});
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

TEST(GroupedMatmulActivationInfershape, NdWeightLayouts)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        SCOPED_TRACE(dtype);
        auto normal = MakeNdInferShapePara(dtype, {17, 128}, {3, 128, 384});
        ExecuteTestCase(normal, ge::GRAPH_SUCCESS, {{17, 192}});
        auto transposed = MakeNdInferShapePara(dtype, {17, 128}, {3, 384, 128}, true);
        ExecuteTestCase(transposed, ge::GRAPH_SUCCESS, {{17, 192}});
    }
}

TEST(GroupedMatmulActivationInfershape, NdDynamicDimensions)
{
    auto dynamicM = MakeNdInferShapePara(ge::DT_FLOAT16, {-1, 128}, {3, 128, 384});
    ExecuteTestCase(dynamicM, ge::GRAPH_SUCCESS, {{-1, 192}});
    auto dynamicN = MakeNdInferShapePara(ge::DT_BF16, {17, 128}, {3, -1, 128}, true);
    ExecuteTestCase(dynamicN, ge::GRAPH_SUCCESS, {{17, -1}});
}

TEST(GroupedMatmulActivationInfershape, NdInvalidShapes)
{
    auto badX = MakeNdInferShapePara(ge::DT_FLOAT16, {1, 17, 128}, {3, 128, 384});
    ExecuteTestCase(badX, ge::GRAPH_FAILED, {});
    auto badWeight = MakeNdInferShapePara(ge::DT_BF16, {17, 128}, {128, 384});
    ExecuteTestCase(badWeight, ge::GRAPH_FAILED, {});
    auto unknownRank = MakeNdInferShapePara(ge::DT_FLOAT16, {17, 128}, {-2});
    ExecuteTestCase(unknownRank, ge::GRAPH_FAILED, {});
    auto misalignedN = MakeNdInferShapePara(ge::DT_FLOAT16, {17, 128}, {3, 64, 128}, true);
    ExecuteTestCase(misalignedN, ge::GRAPH_FAILED, {});
    auto zeroN = MakeNdInferShapePara(ge::DT_BF16, {17, 128}, {3, 128, 0});
    ExecuteTestCase(zeroN, ge::GRAPH_FAILED, {});
}

TEST(GroupedMatmulActivationInfershape, NdMissingWeight)
{
    auto para = MakeNdInferShapePara(ge::DT_BF16, {17, 128}, {3, 128, 384});
    constexpr size_t WEIGHT_INDEX = 3;
    para.inputInstanceNum_[WEIGHT_INDEX] = 0;
    para.inputTensorDesc_.erase(para.inputTensorDesc_.begin() + WEIGHT_INDEX);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

void CheckInferDataType(ge::DataType inputType, ge::DataType expectedType)
{
    auto reg = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(reg, nullptr);
    auto impl = reg->GetOpImpl("GroupedMatmulActivation");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType inDtypes[6] = {inputType, ge::DT_FLOAT8_E8M0, ge::DT_INT64,
                                inputType, ge::DT_FLOAT8_E8M0, ge::DT_BF16};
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
    EXPECT_EQ(ctx->GetOutputDataType(0), expectedType);
}

TEST(GroupedMatmulActivationInfershape, InferDataTypeSetsBf16)
{
    CheckInferDataType(ge::DT_FLOAT4_E2M1, ge::DT_BF16);
}

TEST(GroupedMatmulActivationInfershape, NdInferDataTypeMatchesInput)
{
    CheckInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT16);
    CheckInferDataType(ge::DT_BF16, ge::DT_BF16);
}

} // namespace
