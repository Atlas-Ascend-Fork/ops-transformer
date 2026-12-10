/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUPED_MATMUL_INFER_SHAPE_STUB_H
#define GROUPED_MATMUL_INFER_SHAPE_STUB_H

#include "opdev/make_op_executor.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include <vector>

std::vector<op::Shape>& GroupedMatmulInputShapesForUt()
{
    static thread_local std::vector<op::Shape> shapes;
    return shapes;
}

bool& GroupedMatmulInferShapeStubEnabled()
{
    static thread_local bool enabled = false;
    return enabled;
}

// API UTs exercise parameter checks; real inference is covered by op_host UTs.
// The common stub returns success without setting shapes. Model single-tensor
// split-M (including multiple rank-2 NZ weights) here so the production
// output-shape check can still run unchanged.
inline aclnnStatus InferGroupedMatmulShapeForUt(const aclTensorList* x, const aclTensorList* weight,
                                                const aclTensorList* out, int64_t groupType, bool transposeWeight,
                                                const aclIntArray* tuningConfig, const aclTensor* groupList)
{
    // L0 receives contiguous physical views after the API has processed transpose strides.
    // Model HiF4 output inference from these views, independently of CSV case names.
    if (x != nullptr && weight != nullptr && out != nullptr && x->Size() == 1 && weight->Size() == 1 &&
        out->Size() == 1 && (*x)[0] != nullptr && (*weight)[0] != nullptr && (*out)[0] != nullptr &&
        (*x)[0]->GetDataType() == Ops::Transformer::DT_HIFLOAT4 &&
        (*weight)[0]->GetDataType() == Ops::Transformer::DT_HIFLOAT4) {
        const auto& xShape = (*x)[0]->GetViewShape();
        const auto& wShape = (*weight)[0]->GetViewShape();
        const auto weightRank = wShape.GetDimNum();
        if (xShape.GetDimNum() != 2 || (weightRank != 2 && weightRank != 3)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        const auto n = wShape.GetDim(weightRank - (transposeWeight ? 2 : 1));
        op::Shape shape;
        if (groupType == 0) {
            shape = op::Shape{xShape.GetDim(0), n};
        } else if (groupType == 2 && groupList != nullptr && groupList->GetViewShape().GetDimNum() == 1) {
            shape = op::Shape{groupList->GetViewShape().GetDim(0), xShape.GetDim(1), n};
        } else {
            return ACLNN_ERR_PARAM_INVALID;
        }
        auto* output = const_cast<aclTensor*>((*out)[0]);
        output->SetViewShape(shape);
        output->SetStorageShape(shape);
        output->SetOriginalShape(shape);
        return ACLNN_SUCCESS;
    }
    if (GroupedMatmulInferShapeStubEnabled() && groupType == 2 && x != nullptr && weight != nullptr && out != nullptr &&
        groupList != nullptr && x->Size() == 1 && weight->Size() == 1 && out->Size() == 1) {
        const auto& xShape = (*x)[0]->GetViewShape();
        const auto& wShape = (*weight)[0]->GetViewShape();
        const op::Shape shape{groupList->GetViewShape().GetDim(0), xShape.GetDim(1), wShape.GetDim(1)};
        auto* output = const_cast<aclTensor*>((*out)[0]);
        output->SetViewShape(shape);
        output->SetStorageShape(shape);
        output->SetOriginalShape(shape);
        return ACLNN_SUCCESS;
    }
    if (GroupedMatmulInferShapeStubEnabled() && groupType == -1 && x != nullptr && weight != nullptr &&
        out != nullptr && weight->Size() > 0 && (*weight)[0]->GetDataType() == op::DataType::DT_INT4) {
        auto& shapes = GroupedMatmulInputShapesForUt();
        shapes.clear();
        if (x->Size() != weight->Size() || x->Size() != out->Size()) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        for (size_t i = 0; i < x->Size(); ++i) {
            const auto& input = (*x)[i]->GetViewShape();
            const auto& w = (*weight)[i]->GetViewShape();
            shapes.push_back(input);
            if (input.GetDimNum() != 2 || w.GetDimNum() != 2) {
                return ACLNN_ERR_PARAM_INVALID;
            }
            const op::Shape shape{input.GetDim(0), w.GetDim(transposeWeight ? 0 : 1)};
            auto* output = const_cast<aclTensor*>((*out)[i]);
            output->SetViewShape(shape);
            output->SetStorageShape(shape);
            output->SetOriginalShape(shape);
        }
        return ACLNN_SUCCESS;
    }
    if (!GroupedMatmulInferShapeStubEnabled() || groupType != 0 || x == nullptr || weight == nullptr ||
        out == nullptr || x->Size() != 1 || weight->Size() == 0 || out->Size() != 1) {
        return ACLNN_SUCCESS;
    }
    const auto& xShape = (*x)[0]->GetViewShape();
    const auto& wShape = (*weight)[0]->GetViewShape();
    const auto weightRank = wShape.GetDimNum();
    if (xShape.GetDimNum() != 2 || (weightRank != 2 && weightRank != 3)) {
        return ACLNN_SUCCESS;
    }
    (void)tuningConfig;
    const op::Shape shape{xShape.GetDim(0), wShape.GetDim(weightRank - (transposeWeight ? 2 : 1))};
    auto* output = const_cast<aclTensor*>((*out)[0]);
    output->SetViewShape(shape);
    output->SetStorageShape(shape);
    output->SetOriginalShape(shape);
    return ACLNN_SUCCESS;
}

#undef INFER_SHAPE
#define INFER_SHAPE(KERNEL_NAME, ...) \
    InferGroupedMatmulShapeForUt(x, weight, out, groupType, transposeWeight, tuningConfig, groupListOptional)

#endif
