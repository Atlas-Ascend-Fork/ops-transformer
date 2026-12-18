/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file all_reduce_mhc_norm_proto.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

using namespace ge;

namespace ops {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* h = context->GetInputShape(1);
    const auto* residual = context->GetInputShape(2);
    const auto* comb = context->GetInputShape(3);
    const auto* post = context->GetInputShape(4);
    if (h == nullptr || residual == nullptr || comb == nullptr || post == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // AllReduce mHC shapes, T=6 or T=8:
    // h/reduced/y/norm [T, 5120], z [T, 4, 5120],
    // new_post/new_pre [T, 4], new_comb [T, 4, 4].
    *context->GetOutputShape(0) = *h;
    *context->GetOutputShape(1) = *residual;
    *context->GetOutputShape(2) = *h;
    *context->GetOutputShape(3) = *post;
    *context->GetOutputShape(4) = *comb;
    *context->GetOutputShape(5) = *post;
    *context->GetOutputShape(6) = *h;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(1));
    context->SetOutputDataType(1, context->GetInputDataType(2));
    context->SetOutputDataType(2, context->GetInputDataType(1));
    context->SetOutputDataType(3, context->GetInputDataType(4));
    context->SetOutputDataType(4, context->GetInputDataType(3));
    context->SetOutputDataType(5, context->GetInputDataType(4));
    context->SetOutputDataType(6, context->GetInputDataType(1));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AllReduceMhcNorm).InferShape(InferShape).InferDataType(InferDataType);

} // namespace ops
