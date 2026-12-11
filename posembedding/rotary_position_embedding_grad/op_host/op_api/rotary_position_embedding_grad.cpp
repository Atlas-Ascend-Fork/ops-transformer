/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rotary_position_embedding_grad.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(RotaryPositionEmbeddingGrad);

const std::array<const aclTensor*, 3> RotaryPositionEmbeddingGrad(const aclTensor* dy, const aclTensor* cos,
                                                                  const aclTensor* sin, const aclTensor* x,
                                                                  int64_t mode, aclOpExecutor* executor)
{
    L0_DFX(RotaryPositionEmbeddingGrad, dy, cos, sin, x, mode);
    if (dy == nullptr || cos == nullptr || sin == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "RotaryPositionEmbeddingGrad: dy/cos/sin must not be null.");
        return {nullptr, nullptr, nullptr};
    }
    DataType outType = dy->GetDataType();
    Format format = dy->GetStorageFormat();
    auto dx = executor->AllocTensor(outType, format, format);
    auto dcos = executor->AllocTensor(outType, format, format);
    auto dsin = executor->AllocTensor(outType, format, format);

    auto ret =
        INFER_SHAPE(RotaryPositionEmbeddingGrad, OP_INPUT(dy, cos, sin, x), OP_OUTPUT(dx, dcos, dsin), OP_ATTR(mode));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "RotaryPositionEmbeddingGrad InferShape failed, ret is %d.",
                static_cast<int32_t>(ret));
        return {nullptr, nullptr, nullptr};
    }
    ret = ADD_TO_LAUNCHER_LIST_AICORE(RotaryPositionEmbeddingGrad, OP_INPUT(dy, cos, sin, x), OP_OUTPUT(dx, dcos, dsin),
                                      OP_ATTR(mode));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "RotaryPositionEmbeddingGrad launch kernel failed, ret is %d.",
                static_cast<int32_t>(ret));
        return {nullptr, nullptr, nullptr};
    }
    return {dx, dcos, dsin};
}
} // namespace l0op
