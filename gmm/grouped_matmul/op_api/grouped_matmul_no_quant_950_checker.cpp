/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grouped_matmul_no_quant_950_checker.h"
#include "log/log.h"
#include "gmm/common/op_api/gmm_tensor_storage_check.h"
#include "gmm/common/op_host/log_format_util.h"

using namespace gmm;

constexpr int64_t MAX_LENGTH = 1024UL;

aclnnStatus AclnnGroupedMatmulNoQuantDAV3510Checker::CheckGroupedMatmulGroupSizeNoQuantDAV3510()
{
    CHECK_COND(CheckTensorListLength(gmmParams_.x, "x") == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "Invalid length of tensorList x in no quant case.");
    CHECK_COND(CheckTensorListLength(gmmParams_.weight, "weight") == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "Invalid length of tensorList weight in no quant case.");
    const char* opName = GetAclnnGetWorkspaceSizeOpName(gmmParams_.apiVersion);
    for (size_t i = 0; i < gmmParams_.weight->Size(); ++i) {
        const auto& xShape = (*gmmParams_.x)[gmmParams_.x->Size() == 1 ? 0 : i]->GetViewShape();
        const auto& weightShape = (*gmmParams_.weight)[i]->GetViewShape();
        CHECK_RET(CheckMKNRange(opName, xShape, weightShape.GetDim(weightShape.GetDimNum() - 1)),
                  ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulNoQuantDAV3510Checker::CheckTensorListLength(const aclTensorList* tensorList,
                                                                           const char* paramName) const
{
    size_t groupSize = 0;
    if (tensorList != nullptr) {
        groupSize = tensorList->Size();
    }
    if (groupSize > MAX_LENGTH) {
        OP_LOGE_FOR_INVALID_LISTSIZE(GetAclnnGetWorkspaceSizeOpName(gmmParams_.apiVersion), paramName,
                                     std::to_string(groupSize).c_str(),
                                     ("no more than " + std::to_string(MAX_LENGTH)).c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
