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
 * \file aclnn_ffn_worker_batching_check.h
 * \brief aclnn 公共入口的输出 shape 校验。Inner 接口由 OpDef 生成、不核对调用方输出的 view
 *        shape，V1/V2 入口在转发前按接口契约（y=(Y,H)、groupList=(expertNum,2) 等）受控拒绝。
 *        属性本身非法时不在此展开推导，交回 Inner 的既有校验链报错。
 */

#ifndef OP_API_INC_FFN_WORKER_BATCHING_CHECK_H_
#define OP_API_INC_FFN_WORKER_BATCHING_CHECK_H_

#include <cstdint>
#include <limits>
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

namespace FfnWorkerBatchingCheck {
constexpr size_t MAX_OUT_SHAPE_LEN = 4;
constexpr int64_t MXFP_SCALE_GROUP = 32;
constexpr int64_t TOKEN_DTYPE_FP8_MIN = 3;
constexpr int64_t TOKEN_DTYPE_FP8_MAX = 5;

struct OutputShapeExpect {
    const char* name;
    const aclTensor* tensor;
    const int64_t* dims;
    size_t dimNum;
};

inline bool ShapeEquals(const aclTensor* tensor, const int64_t* dims, size_t dimNum)
{
    const op::Shape& shape = tensor->GetViewShape();
    if (shape.GetDimNum() != dimNum) {
        return false;
    }
    for (size_t i = 0; i < dimNum; i++) {
        if (shape.GetDim(i) != dims[i]) {
            return false;
        }
    }
    return true;
}

inline aclnnStatus CheckTensorContiguous(const aclTensor* scheduleContext, const aclTensor* y,
                                         const aclTensor* groupList, const aclTensor* sessionIds,
                                         const aclTensor* microBatchIds, const aclTensor* tokenIds,
                                         const aclTensor* expertOffsets, const aclTensor* dynamicScale,
                                         const aclTensor* actualTokenNum)
{
    const aclTensor* tensors[] = {scheduleContext, y,        groupList,     sessionIds,
                                  microBatchIds,   tokenIds, expertOffsets, dynamicScale,
                                  actualTokenNum};
    const char* tensorNames[] = {"scheduleContext", "y",        "groupList",     "sessionIds",
                                 "microBatchIds",   "tokenIds", "expertOffsets", "dynamicScale",
                                 "actualTokenNum"};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) {
        if (tensors[i] != nullptr && !op::IsContiguous(tensors[i])) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s must be contiguous: non-contiguous tensor is not supported.",
                    tensorNames[i]);
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus CheckOutputShapes(int64_t expertNum, const aclIntArray* maxOutShape, int64_t tokenDtype,
                                     const aclTensor* y, const aclTensor* groupList, const aclTensor* sessionIds,
                                     const aclTensor* microBatchIds, const aclTensor* tokenIds,
                                     const aclTensor* expertOffsets, const aclTensor* dynamicScale,
                                     const aclTensor* actualTokenNum)
{
    if (maxOutShape == nullptr || maxOutShape->Size() != MAX_OUT_SHAPE_LEN) {
        return ACLNN_SUCCESS;
    }
    const int64_t A = (*maxOutShape)[0];
    const int64_t BS = (*maxOutShape)[1];
    const int64_t K = (*maxOutShape)[2];
    const int64_t H = (*maxOutShape)[3];
    if (A <= 0 || BS <= 0 || K <= 0 || H <= 0) {
        return ACLNN_SUCCESS;
    }
    // 推导前先防溢出：乘法本身越界时无法给出期望值，交回 Inner 的属性校验报错。
    if (A > std::numeric_limits<int64_t>::max() / BS) {
        return ACLNN_SUCCESS;
    }
    const int64_t aBs = A * BS;
    if (aBs > std::numeric_limits<int64_t>::max() / K) {
        return ACLNN_SUCCESS;
    }
    const int64_t Y = aBs * K;

    const int64_t yDims[] = {Y, H};
    const int64_t groupListDims[] = {expertNum, 2};
    const int64_t yDim[] = {Y};
    // H/32+(H%32!=0): H 接近 int64 上限时 (H+31) 会先溢出, 用除法形式; H<=0 由 Inner 链拒绝。
    const int64_t scaleDims[] = {Y, H / MXFP_SCALE_GROUP + ((H % MXFP_SCALE_GROUP) != 0 ? 1 : 0)};
    const int64_t oneDim[] = {1};
    const bool mxScale = tokenDtype >= TOKEN_DTYPE_FP8_MIN && tokenDtype <= TOKEN_DTYPE_FP8_MAX;
    const size_t scaleDimNum = mxScale ? 2 : 1;
    const OutputShapeExpect expects[] = {{"y", y, yDims, 2},
                                         {"groupList", groupList, groupListDims, 2},
                                         {"sessionIds", sessionIds, yDim, 1},
                                         {"microBatchIds", microBatchIds, yDim, 1},
                                         {"tokenIds", tokenIds, yDim, 1},
                                         {"expertOffsets", expertOffsets, yDim, 1},
                                         {"dynamicScale", dynamicScale, mxScale ? scaleDims : yDim, scaleDimNum},
                                         {"actualTokenNum", actualTokenNum, oneDim, 1}};
    for (const auto& expect : expects) {
        // 空指针不在此拦截，由 Inner 的空指针检查统一报错。
        if (expect.tensor == nullptr) {
            continue;
        }
        if (!ShapeEquals(expect.tensor, expect.dims, expect.dimNum)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Output %s shape mismatch: expected derived from expertNum %ld and "
                    "maxOutShape [%ld, %ld, %ld, %ld], but got %s.",
                    expect.name, expertNum, A, BS, K, H, op::ToString(expect.tensor->GetViewShape()).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}
} // namespace FfnWorkerBatchingCheck

#endif // OP_API_INC_FFN_WORKER_BATCHING_CHECK_H_
