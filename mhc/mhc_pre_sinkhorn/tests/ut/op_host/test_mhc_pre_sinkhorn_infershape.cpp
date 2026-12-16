/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <limits>
#include <vector>
#include <gtest/gtest.h>

#include "base/registry/op_impl_space_registry_v2.h"
#include "infer_shape_case_executor.h"
#include "infer_shape_context_faker.h"

namespace {
gert::InfershapeContextPara MakeInferShapeContext(int64_t n, int64_t numIters)
{
    const int64_t batch = 1;
    const int64_t seqLen = 2;
    const int64_t hiddenDim = 128;
    return gert::InfershapeContextPara(
        "MhcPreSinkhorn",
        {
            {{{batch, seqLen, n, hiddenDim}, {batch, seqLen, n, hiddenDim}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{24, 512}, {24, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{24}, {24}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"hc_mult", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
            {"num_iters", Ops::Transformer::AnyValue::CreateFrom<int64_t>(numIters)},
            {"hc_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
            {"norm_eps", Ops::Transformer::AnyValue::CreateFrom<float>(1e-6f)},
            {"need_backward", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"enable_hf32", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        {1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1, 1});
}

TEST(MhcPreSinkhornInferShape, RejectsExtremeNBeforeShapeMultiplication)
{
    auto context = MakeInferShapeContext(std::numeric_limits<int64_t>::max(), 20);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(MhcPreSinkhornInferShape, RejectsInvalidNumItersBeforeShapeMultiplication)
{
    for (int64_t numIters : {int64_t{0}, std::numeric_limits<int64_t>::max()}) {
        SCOPED_TRACE(numIters);
        auto context = MakeInferShapeContext(4, numIters);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST(MhcPreSinkhornInferShape, PropagatesUnknownRankToAllOutputs)
{
    auto context = MakeInferShapeContext(4, 20);
    context.inputTensorDesc_[0] =
        gert::InfershapeContextPara::TensorDescription({{{-2}, {-2}}, ge::DT_BF16, ge::FORMAT_ND});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-2}, {-2}, {-2}, {-2}, {-2}, {-2}, {-2}, {-2}});
}

TEST(MhcPreSinkhornInferShape, PropagatesUnknownNAxisDimension)
{
    auto context = MakeInferShapeContext(4, 20);
    context.inputTensorDesc_[0] = gert::InfershapeContextPara::TensorDescription(
        {{{1, 2, -1, 128}, {1, 2, -1, 128}}, ge::DT_BF16, ge::FORMAT_ND});
    ExecuteTestCase(
        context, ge::GRAPH_SUCCESS,
        {{1, 2, 128}, {1, 2, -1}, {1, 2, -1}, {1, 2, -1}, {1, 2, -1}, {1, 2, 1}, {40, 1, 2, -1}, {40, 1, 2, -1, -1}});
}

TEST(MhcPreSinkhornInferShape, AcceptsSupportedNAndNumIters)
{
    auto context = MakeInferShapeContext(4, 20);
    ExecuteTestCase(
        context, ge::GRAPH_SUCCESS,
        {{1, 2, 128}, {1, 2, 4}, {1, 2, 16}, {1, 2, 4}, {1, 2, 24}, {1, 2, 1}, {40, 1, 2, 4}, {40, 1, 2, 4, 4}});
}
} // namespace
