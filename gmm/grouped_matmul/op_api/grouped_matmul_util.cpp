/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grouped_matmul_util.h"
#include <utility>
#include "aclnn_kernels/contiguous.h"
#include "opdev/tensor_view_utils.h"
#include "log/log.h"

using namespace gmm;

namespace gmm {
bool IsTransposeLastTwoDims(const aclTensor* tensor)
{
    auto shape = tensor->GetViewShape();
    if (shape.GetDimNum() < MIN_DIM_FOR_TRANSPOSE) {
        return false;
    }
    int64_t dim1 = shape.GetDimNum() - 1;
    int64_t dim2 = shape.GetDimNum() - 2;
    auto strides = tensor->GetViewStrides();
    if (strides[dim2] == 1 && strides[dim1] == shape.GetDim(dim2)) {
        int64_t tmpNxD = shape.GetDim(dim1) * shape.GetDim(dim2);
        if (shape.GetDimNum() == MIN_DIM_FOR_TRANSPOSE) {
            return true;
        }
        for (int64_t batchDim = shape.GetDimNum() - 3; batchDim >= 0; batchDim--) {
            if (strides[batchDim] != tmpNxD) {
                return false;
            }
            tmpNxD *= shape.GetDim(batchDim);
        }
        return true;
    }
    return false;
}

bool IsTransposeForMxShape(const aclTensor* tensor)
{
    auto shape = tensor->GetViewShape();
    if (shape.GetDimNum() < MX_SPLIT_K_PER_TOKEN_SCALE_DIM) {
        return false;
    }
    int64_t firstLastDim = shape.GetDimNum() - 1;
    int64_t secondLastDim = shape.GetDimNum() - LAST_SECOND_DIM_INDEX;
    int64_t thirdLastDim = shape.GetDimNum() - LAST_THIRD_DIM_INDEX;
    auto strides = tensor->GetViewStrides();
    if (strides[firstLastDim] == 1 && strides[thirdLastDim] == MXFP_MULTI_BASE_SIZE &&
        strides[secondLastDim] == shape.GetDim(thirdLastDim) * MXFP_MULTI_BASE_SIZE) {
        return true;
    }
    return false;
}

bool IsTransposeForHif4Shape(const aclTensor* tensor)
{
    auto shape = tensor->GetViewShape();
    if (shape.GetDimNum() < MX_SPLIT_K_PER_TOKEN_SCALE_DIM) {
        return false;
    }
    int64_t firstLastDim = shape.GetDimNum() - 1;
    int64_t secondLastDim = shape.GetDimNum() - LAST_SECOND_DIM_INDEX;
    int64_t thirdLastDim = shape.GetDimNum() - LAST_THIRD_DIM_INDEX;
    auto strides = tensor->GetViewStrides();
    if (strides[firstLastDim] == 1 && strides[thirdLastDim] == 1 &&
        strides[secondLastDim] == shape.GetDim(thirdLastDim) * 1) {
        return true;
    }
    return false;
}

aclTensor* CreateSplitKScaleView(const aclTensor* input, aclOpExecutor* executor)
{
    auto shape = input->GetViewShape();
    if (shape.GetDimNum() != MX_SPLIT_K_PER_TOKEN_SCALE_DIM || input->GetViewStrides().size() != shape.GetDimNum()) {
        return nullptr;
    }
    std::swap(shape[0], shape[1]); // [M, S, pack] -> [S, M, pack]
    if (input->GetDataType() != op::DataType::DT_FLOAT8_E8M0) {
        return executor->CreateView(input, shape, input->GetViewOffset());
    }

    auto strides = input->GetViewStrides();
    std::swap(strides[0], strides[1]); // Keep the row stride with M even when S is 1.
    auto* view = executor->CreateView(input, shape, input->GetStorageShape(), strides, input->GetViewOffset());
    if (view != nullptr) {
        // CreateView can shrink the storage shape for a slice with a nonzero offset.
        view->SetStorageShape(input->GetStorageShape());
    }
    return view;
}

aclTensor* CreateContiguousSplitKScale(const aclTensor* input, aclOpExecutor* executor)
{
    auto* view = CreateSplitKScaleView(input, executor);
    if (view == nullptr || op::IsContiguous(view)) {
        return view;
    }
    // E8M0 has one byte per element. Copy the payload as bytes because the
    // AICPU transpose used by Contiguous does not support E8M0 on all releases.
    view->SetDataType(op::DataType::DT_UINT8);
    const auto* bytes = l0op::Contiguous(view, executor);
    if (bytes == nullptr) {
        return nullptr;
    }
    auto* scale = executor->CreateView(bytes, bytes->GetViewShape(), bytes->GetViewOffset());
    if (scale != nullptr) {
        scale->SetDataType(input->GetDataType());
    }
    return scale;
}

bool CreateContiguousTensorListForPertoken(const aclTensorList* tensorList, std::vector<aclTensor*>& newTensorList,
                                           aclOpExecutor* executor)
{
    for (uint64_t idx = 0; idx < (*tensorList).Size(); idx++) {
        const aclTensor* inputTensor = (*tensorList)[idx];
        if (inputTensor->GetViewShape().GetDimNum() < MX_SPLIT_K_PER_TOKEN_SCALE_DIM) {
            continue;
        }
        auto* tensor = CreateContiguousSplitKScale(inputTensor, executor);
        if (tensor == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("GroupedMatmul", "contiguous per-token scale view",
                                                     "CreateView for contiguous per-token scale failed");
            return false;
        }
        tensor->SetStorageFormat(inputTensor->GetStorageFormat());
        newTensorList.emplace_back(tensor);
    }
    return true;
}

bool CreateContiguousTensorListForMXTypeMScale(const aclTensorList* tensorList, std::vector<aclTensor*>& newTensorList,
                                               aclOpExecutor* executor)
{
    op::Shape shape;
    for (uint64_t idx = 0; idx < (*tensorList).Size(); idx++) {
        const aclTensor* inputTensor = (*tensorList)[idx];
        op::Shape viewShape = inputTensor->GetViewShape();
        shape.SetScalar();
        if (viewShape.GetDimNum() < MX_MULTI_ANTIQUANT_SCALE_DIM) {
            continue;
        } else if (viewShape.GetDimNum() == MX_MULTI_ANTIQUANT_SCALE_DIM) {
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - LAST_SECOND_DIM_INDEX));
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - LAST_THIRD_DIM_INDEX));
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - 1));
        } else {
            shape.AppendDim(viewShape.GetDim(0));
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - LAST_SECOND_DIM_INDEX));
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - LAST_THIRD_DIM_INDEX));
            shape.AppendDim(viewShape.GetDim(viewShape.GetDimNum() - 1));
        }
        aclTensor* tensor =
            executor->CreateView(inputTensor, shape, inputTensor->GetViewOffset()); // use executor to create tensor
        if (tensor == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("GroupedMatmul", "contiguous MX scale view",
                                                     "CreateView for contiguous MX scale failed");
            return false;
        }
        tensor->SetStorageFormat(inputTensor->GetStorageFormat());
        newTensorList.emplace_back(tensor);
    }
    return true;
}

bool CreateContiguousTensorList(const aclTensorList* tensorList, std::vector<aclTensor*>& newTensorList,
                                aclOpExecutor* executor)
{
    op::Shape shape;
    for (uint64_t idx = 0; idx < (*tensorList).Size(); idx++) {
        const aclTensor* inputTensor = (*tensorList)[idx];
        op::Shape viewShape = inputTensor->GetViewShape();
        uint32_t viewShapeDimsNum = viewShape.GetDimNum();
        shape.SetScalar();
        // 2: the second last dimension; in for-loops, it indicates dimensions before the second last remain unchanged.
        for (uint32_t i = 0; i < viewShapeDimsNum - 2; ++i) {
            shape.AppendDim(viewShape.GetDim(i));
        }
        // viewShapeDimsNum - 1, the dim value of the last dim. viewShapeDimsNum - 2, the dim value of the second last
        // dim.
        shape.AppendDim(viewShape.GetDim(viewShapeDimsNum - 1));
        shape.AppendDim(viewShape.GetDim(viewShapeDimsNum - 2)); // 2:the second last dim.
        aclTensor* tensor =
            executor->CreateView(inputTensor, shape, inputTensor->GetViewOffset()); // use executor to create tensor
        if (tensor == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("GroupedMatmul", "contiguous tensor view",
                                                     "CreateView for contiguous tensor failed");
            return false;
        }
        tensor->SetStorageFormat(inputTensor->GetStorageFormat());
        newTensorList.emplace_back(tensor);
    }
    return true;
}

std::string dTypeToString(const ge::DataType& dtype)
{
    if (DTYPE_STRING.count(dtype) != 0) {
        return DTYPE_STRING.at(dtype);
    } else {
        return std::string(op::ToString(dtype).GetString());
    }
}

const char* GetAclnnGetWorkspaceSizeOpName(GMMApiVersion apiVersion)
{
    switch (apiVersion) {
        case GMMApiVersion::V1:
            return "aclnnGroupedMatmulGetWorkspaceSize";
        case GMMApiVersion::V2:
            return "aclnnGroupedMatmulV2GetWorkspaceSize";
        case GMMApiVersion::V3:
            return "aclnnGroupedMatmulV3GetWorkspaceSize";
        case GMMApiVersion::V4:
            return "aclnnGroupedMatmulV4GetWorkspaceSize";
        case GMMApiVersion::V5:
            return "aclnnGroupedMatmulV5GetWorkspaceSize";
        case GMMApiVersion::WeightNz:
            return "aclnnGroupedMatmulWeightNzGetWorkspaceSize";
        case GMMApiVersion::QuantGroupedMatmulInplaceAdd:
            return "aclnnQuantGroupedMatmulInplaceAddGetWorkspaceSize";
        default:
            return "aclnnGroupedMatmulGetWorkspaceSize";
    }
}

} // namespace gmm
