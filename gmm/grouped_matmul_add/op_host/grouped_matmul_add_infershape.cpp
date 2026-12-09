/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_add.cc
 * \brief
 */

#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;
namespace ops {
static constexpr size_t INDEX_IN_X = 0;
static constexpr size_t INDEX_IN_WEIGHT = 1;
static constexpr size_t INDEX_IN_GROUP_LIST = 2;
static constexpr size_t INDEX_IN_Y = 3;
static constexpr size_t INDEX_OUT_Y = 0;

static graphStatus InferShapeGroupedMatmulAdd(gert::InferShapeContext* context)
{
    auto yShape = context->GetInputShape(INDEX_IN_Y);
    OP_CHECK_IF(yShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "y"), return ge::GRAPH_FAILED);
    auto yRefShape = context->GetOutputShape(INDEX_OUT_Y);
    OP_CHECK_IF(yRefShape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "yRefShape",
                    "Required yRefShape metadata is null; context->GetOutputShape(INDEX_OUT_Y) must "
                    "provide a valid object."),
                return ge::GRAPH_FAILED);

    *yRefShape = *yShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeGroupedMatmulAdd(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetInputDataType(INDEX_IN_X);
    auto wDtype = context->GetInputDataType(INDEX_IN_WEIGHT);
    auto yDtype = context->GetInputDataType(INDEX_IN_Y);

    OP_CHECK_IF(xDtype != wDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x, weight",
                                                       Ops::Base::ToString(static_cast<ge::DataType>(xDtype)) + ", " +
                                                           Ops::Base::ToString(static_cast<ge::DataType>(wDtype)),
                                                       "xDtype must equal to wDtype"),
                return GRAPH_FAILED);

    OP_CHECK_IF(yDtype != ge::DataType::DT_FLOAT && yDtype != xDtype,
                OP_LOGE(context->GetNodeName(), "y dtype must be float32 or match x dtype, got y dtype %s, x dtype %s",
                        Ops::Base::ToString(static_cast<ge::DataType>(yDtype)).c_str(),
                        Ops::Base::ToString(static_cast<ge::DataType>(xDtype)).c_str()),
                return GRAPH_FAILED);
    context->SetOutputDataType(INDEX_OUT_Y, yDtype);

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupedMatmulAdd)
    .InferShape(InferShapeGroupedMatmulAdd)
    .InferDataType(InferDataTypeGroupedMatmulAdd);
} // namespace ops
