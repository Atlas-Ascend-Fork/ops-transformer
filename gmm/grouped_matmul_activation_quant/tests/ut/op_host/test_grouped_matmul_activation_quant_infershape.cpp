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

constexpr int64_t MX_GROUP_SIZE = 64L;
constexpr int64_t MX_SCALE_PAIR = 2L;

template <typename AttrT>
std::vector<AttrT> MakeAttrs(bool transposeWeight, int64_t yDtype)
{
    using Value = Ops::Transformer::AnyValue;
    return {
        {"activation_type", Value::CreateFrom<std::string>("gelu_tanh")},
        {"transpose_weight", Value::CreateFrom<bool>(transposeWeight)},
        {"group_list_type", Value::CreateFrom<int64_t>(0)},
        {"tuning_config", Value::CreateFrom<std::vector<int64_t>>({0})},
        {"quant_mode", Value::CreateFrom<std::string>("mx")},
        {"y_dtype", Value::CreateFrom<int64_t>(yDtype)},
        {"round_mode", Value::CreateFrom<std::string>("rint")},
        {"scale_alg", Value::CreateFrom<int64_t>(0)},
        {"dst_type_max", Value::CreateFrom<float>(0.0F)},
    };
}

gert::InfershapeContextPara MakeConsistentInferShapePara(int64_t m, int64_t k, int64_t n, int64_t groupNum,
                                                         bool transposeWeight)
{
    using Desc = gert::InfershapeContextPara::TensorDescription;
    auto mk = [](const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format fmt = ge::FORMAT_ND) {
        return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, fmt);
    };
    const int64_t kBlocks = (k < 0) ? -1L : ((k + MX_GROUP_SIZE - 1L) / MX_GROUP_SIZE);
    const std::vector<int64_t> weightShape =
        transposeWeight ? std::vector<int64_t>{groupNum, n, k} : std::vector<int64_t>{groupNum, k, n};
    const std::vector<int64_t> weightScaleShape = transposeWeight ?
                                                      std::vector<int64_t>{groupNum, n, kBlocks, MX_SCALE_PAIR} :
                                                      std::vector<int64_t>{groupNum, kBlocks, n, MX_SCALE_PAIR};
    return gert::InfershapeContextPara(
        "GroupedMatmulActivationQuant",
        {mk({m, k}, ge::DT_FLOAT8_E4M3FN), mk({groupNum}, ge::DT_INT64),
         mk(weightShape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ), mk(weightScaleShape, ge::DT_FLOAT8_E8M0),
         mk({groupNum, n}, ge::DT_FLOAT), mk({m, kBlocks, MX_SCALE_PAIR}, ge::DT_FLOAT8_E8M0)},
        {mk({0, 0}, ge::DT_FLOAT8_E4M3FN), mk({0, 0, 0}, ge::DT_FLOAT8_E8M0)},
        MakeAttrs<gert::InfershapeContextPara::OpAttr>(transposeWeight, static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN)),
        {1, 1, 1, 1, 1, 1}, {1, 1});
}

gert::InfershapeContextPara MakeCustomInferShapePara(const std::vector<int64_t>& xShape,
                                                     const std::vector<int64_t>& weightScaleShape, bool transposeWeight)
{
    using Desc = gert::InfershapeContextPara::TensorDescription;
    auto mk = [](const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format fmt = ge::FORMAT_ND) {
        return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, fmt);
    };
    return gert::InfershapeContextPara(
        "GroupedMatmulActivationQuant",
        {mk(xShape, ge::DT_FLOAT8_E4M3FN), mk({1}, ge::DT_INT64),
         mk({1, 128, 128}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_FRACTAL_NZ), mk(weightScaleShape, ge::DT_FLOAT8_E8M0),
         mk({1, 128}, ge::DT_FLOAT), mk({64, 2, 2}, ge::DT_FLOAT8_E8M0)},
        {mk({0, 0}, ge::DT_FLOAT8_E4M3FN), mk({0, 0, 0}, ge::DT_FLOAT8_E8M0)},
        MakeAttrs<gert::InfershapeContextPara::OpAttr>(transposeWeight, static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN)),
        {1, 1, 1, 1, 1, 1}, {1, 1});
}

TEST(GroupedMatmulActivationQuantInfershape, ValidNonTransposeAndTranspose)
{
    auto paraNoTrans = MakeConsistentInferShapePara(64, 128, 128, 1, false);
    ExecuteTestCase(paraNoTrans, ge::GRAPH_SUCCESS, {{64, 128}, {64, 2, 2}});

    auto paraTrans = MakeConsistentInferShapePara(96, 256, 64, 2, true);
    ExecuteTestCase(paraTrans, ge::GRAPH_SUCCESS, {{96, 64}, {96, 1, 2}});
}

TEST(GroupedMatmulActivationQuantInfershape, DynamicNDim)
{
    auto paraDyn = MakeConsistentInferShapePara(-1, 128, -1, 1, false);
    ExecuteTestCase(paraDyn, ge::GRAPH_SUCCESS, {{-1, -1}, {-1, -1, 2}});
}

TEST(GroupedMatmulActivationQuantInfershape, InvalidDimsAndNAlignment)
{
    auto badXDim = MakeCustomInferShapePara({}, {1, 2, 128, 2}, false);
    ExecuteTestCase(badXDim, ge::GRAPH_FAILED, {});

    auto badScaleDim = MakeCustomInferShapePara({64, 128}, {1, 2, 128}, false);
    ExecuteTestCase(badScaleDim, ge::GRAPH_FAILED, {});

    auto badNAlign = MakeConsistentInferShapePara(64, 128, 96, 1, false);
    ExecuteTestCase(badNAlign, ge::GRAPH_FAILED, {});
}

TEST(GroupedMatmulActivationQuantInfershape, InferDataTypeExplicitAndUndefinedFallback)
{
    auto reg = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(reg, nullptr);
    auto impl = reg->GetOpImpl("GroupedMatmulActivationQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    auto runInferDtype = [&](ge::DataType xDtype, ge::DataType weightDtype, int64_t yDtypeAttr, ge::DataType expectY) {
        ge::DataType inDtypes[6] = {xDtype,       ge::DT_INT64,      weightDtype, ge::DT_FLOAT8_E8M0,
                                    ge::DT_FLOAT, ge::DT_FLOAT8_E8M0};
        std::vector<void*> iv;
        for (auto& d : inDtypes) {
            iv.push_back(&d);
        }
        auto holder = gert::InferDataTypeContextFaker()
                          .SetOpType("GroupedMatmulActivationQuant")
                          .NodeIoNum(6, 2)
                          .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::FORMAT_ND, ge::FORMAT_ND)
                          .InputDataTypes(iv)
                          .NodeAttrs(MakeAttrs<std::pair<std::string, Ops::Transformer::AnyValue>>(false, yDtypeAttr))
                          .Build();
        auto* ctx = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(ctx, nullptr);
        EXPECT_EQ(impl->infer_datatype(ctx), ge::GRAPH_SUCCESS);
        EXPECT_EQ(ctx->GetOutputDataType(0), expectY);
        EXPECT_EQ(ctx->GetOutputDataType(1), ge::DT_FLOAT8_E8M0);
    };

    runInferDtype(ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, static_cast<int64_t>(ge::DT_FLOAT8_E5M2),
                  ge::DT_FLOAT8_E5M2);
    runInferDtype(ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E2M1, static_cast<int64_t>(ge::DT_UNDEFINED), ge::DT_FLOAT4_E2M1);
}

} // namespace
