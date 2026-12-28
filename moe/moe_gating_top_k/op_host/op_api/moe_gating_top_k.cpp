/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_gating_top_k.cpp
 * \brief
 */

#include "moe_gating_top_k.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "external/aclnn_kernels/aclnn_platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MoeGatingTopK);

namespace {
bool CheckOutputShapes(const aclTensor* x, int64_t k, const aclTensor* yOut, const aclTensor* expertIdxOut,
                       const aclTensor* outOut)
{
    const auto& xShape = x->GetViewShape();
    if (xShape.GetDimNum() != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must be 2-dimensional before launching MoeGatingTopK.");
        return false;
    }
    const int64_t rows = xShape.GetDim(0);
    const int64_t expertCount = xShape.GetDim(1);
    const auto checkShape = [](const aclTensor* tensor, const char* name, int64_t dim0, int64_t dim1) {
        const auto& shape = tensor->GetViewShape();
        if (shape.GetDimNum() != 2 || shape.GetDim(0) != dim0 || shape.GetDim(1) != dim1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s shape must be [%ld, %ld].", name, dim0, dim1);
            return false;
        }
        return true;
    };
    return checkShape(yOut, "yOut", rows, k) && checkShape(expertIdxOut, "expertIdxOut", rows, k) &&
           checkShape(outOut, "outOut", rows, expertCount);
}
} // namespace

MoeGatingTopKResult MoeGatingTopK(const aclTensor* x, const aclTensor* bias, const aclTensor* input_ids,
                                  const aclTensor* tid2eid, int64_t k, int64_t k_group, int64_t group_count,
                                  int64_t group_select_mode, int64_t renorm, int64_t norm_type, bool out_flag,
                                  double routed_scaling_factor, double eps, const aclTensor* y_out,
                                  const aclTensor* expert_idx_out, const aclTensor* out_out, aclOpExecutor* executor,
                                  const aclTensor* additionalBias, const aclTensor* tokenMask)
{
    L0_DFX(MoeGatingTopK, x, bias, input_ids, tid2eid, additionalBias, tokenMask, k, k_group, group_count,
           group_select_mode, renorm, norm_type, out_flag, routed_scaling_factor, eps, y_out, expert_idx_out, out_out);

    MoeGatingTopKResult emptyResult = {nullptr, nullptr, nullptr};
    if (!CheckOutputShapes(x, k, y_out, expert_idx_out, out_out)) {
        return emptyResult;
    }
    auto y = executor->AllocTensor(y_out->GetViewShape(), y_out->GetDataType(), Format::FORMAT_ND);
    auto expert_idx =
        executor->AllocTensor(expert_idx_out->GetViewShape(), expert_idx_out->GetDataType(), Format::FORMAT_ND);
    auto out_out_alloc = executor->AllocTensor(out_out->GetViewShape(), out_out->GetDataType(), Format::FORMAT_ND);

    if (!y->IsEmpty()) {
        float routedScalingFactorFloat = static_cast<float>(routed_scaling_factor);
        float epsFloat = static_cast<float>(eps);
        // Keep the launcher input list consistent with the six-input operator
        // signature. Legacy platforms register the two optional inputs but pass
        // nullptr so their kernels do not use them.
        const aclTensor* emptyAdditionalBias = nullptr;
        const aclTensor* emptyTokenMask = nullptr;
        auto ret = Ops::Transformer::AclnnUtil::IsRegbase() ?
                       ADD_TO_LAUNCHER_LIST_AICORE(MoeGatingTopK,
                                                   OP_INPUT(x, bias, input_ids, tid2eid, additionalBias, tokenMask),
                                                   OP_OUTPUT(y, expert_idx, out_out_alloc),
                                                   OP_ATTR(k, k_group, group_count, group_select_mode, renorm,
                                                           norm_type, out_flag, routedScalingFactorFloat, epsFloat)) :
                       ADD_TO_LAUNCHER_LIST_AICORE(
                           MoeGatingTopK, OP_INPUT(x, bias, input_ids, tid2eid, emptyAdditionalBias, emptyTokenMask),
                           OP_OUTPUT(y, expert_idx, out_out_alloc),
                           OP_ATTR(k, k_group, group_count, group_select_mode, renorm, norm_type, out_flag,
                                   routedScalingFactorFloat, epsFloat));
        OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return emptyResult,
                                             "MoeGatingTopK ADD_TO_LAUNCHER_LIST_AICORE failed.");
    }
    MoeGatingTopKResult result = {y, expert_idx, out_out_alloc};
    return result;
}
} // namespace l0op
