/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_common/op_host/util/op_const_def.h"
#include "op_common/log/log.h"
#include "aclnn_rotary_position_embedding_grad.h"
#include "rotary_position_embedding_grad.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/contiguous.h"
#include "external/aclnn_kernels/aclnn_platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// CHECK_RET only logs "Check <condition> failed.", which does not name the failed step or the return code.
// LogCheckStep logs the failed step and the return code; the caller keeps the check inline and returns the same code.
static void LogCheckStep(const char* step, aclnnStatus status)
{
    OP_LOGE_WITHOUT_REPORT(static_cast<int32_t>(status), "%s failed, ret is %d.", step, static_cast<int32_t>(status));
}

namespace {

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_FLOAT,
                                                                       DataType::DT_BF16};

// 可选输入 xOptional 非空时同样校验（issue 3280/3288：autogen 包装层首段不校验 xOptional 的 dtype/format）
static aclnnStatus CheckDtype(const aclTensor* dy, const aclTensor* cos, const aclTensor* sin, const aclTensor* x,
                              const aclTensor* dx, const aclTensor* dcos, const aclTensor* dsin)
{
    const aclTensor* tensors[] = {dy, cos, sin, x, dx, dcos, dsin};
    for (const aclTensor* t : tensors) {
        if (t != nullptr) {
            OP_CHECK_DTYPE_NOT_SUPPORT(t, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    const aclTensor* others[] = {cos, sin, x, dx, dcos, dsin};
    for (const aclTensor* t : others) {
        if (t != nullptr) {
            OP_CHECK_DTYPE_NOT_SAME(dy, t, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    return ACLNN_SUCCESS;
}

// 与 rope 前向一致：接受 ND/NCHW/NCDHW（ND 家族连续格式），仅拒绝 NZ 等无法归一化的格式
static aclnnStatus CheckFormat(const aclTensor* dy, const aclTensor* cos, const aclTensor* sin, const aclTensor* x,
                               const aclTensor* dx, const aclTensor* dcos, const aclTensor* dsin)
{
    const aclTensor* tensors[] = {dy, cos, sin, x, dx, dcos, dsin};
    const char* names[] = {"dy", "cos", "sin", "x", "dx", "dcos", "dsin"};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) {
        if (tensors[i] == nullptr) {
            continue;
        }
        const Format fmt = tensors[i]->GetStorageFormat();
        if (fmt != Format::FORMAT_ND && fmt != Format::FORMAT_NCHW && fmt != Format::FORMAT_NCDHW) {
            OP_LOGE_FOR_INVALID_FORMAT("RotaryPositionEmbeddingGrad", names[i], op::ToString(fmt).GetString(),
                                       "ND/NCHW/NCDHW");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckModeRange(int64_t mode)
{
    // 文档错误码表：mode 不在支持范围返回 561002；合法枚举 0=half、1=interleave、2=quarter、3=half-interleave
    constexpr int64_t MODE_MAX = 3;
    if (mode < 0 || mode > MODE_MAX) {
        OP_LOGE_FOR_INVALID_VALUE("RotaryPositionEmbeddingGrad", "mode", std::to_string(mode).c_str(),
                                  "0(half), 1(interleave), 2(quarter) or 3(half-interleave)");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    return ACLNN_SUCCESS;
}

// 与 infershape 同源约束的首段静态校验：rank∈{3,4}、cos/sin 同形、rank 相等、末维一致、
// 非末维为 1 或与 dy 相等、dx==dy / dcos==cos / dsin==sin、x 非空时与 dy 同形
static aclnnStatus CheckShape(const aclTensor* dy, const aclTensor* cos, const aclTensor* sin, const aclTensor* x,
                              const aclTensor* dx, const aclTensor* dcos, const aclTensor* dsin)
{
    const auto dyShape = dy->GetViewShape();
    const auto cosShape = cos->GetViewShape();
    const auto sinShape = sin->GetViewShape();
    const auto dyRank = dyShape.GetDimNum();
    if (dyRank != 3 && dyRank != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("RotaryPositionEmbeddingGrad", "dy", std::to_string(dyRank).c_str(), "3D or 4D");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cosShape != sinShape) {
        // The failures below are caused by the input shapes, so they are reported with the parameter names.
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "RotaryPositionEmbeddingGrad", "cos and sin",
            std::string(op::ToString(cosShape).GetString()) + " and " + std::string(op::ToString(sinShape).GetString()),
            "The shapes of input cos and sin should be the same");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cosShape.GetDimNum() != dyRank) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "RotaryPositionEmbeddingGrad", "cos and dy",
            std::string(op::ToString(cosShape).GetString()) + " and " + std::string(op::ToString(dyShape).GetString()),
            "The rank of input cos should be the same as the rank of input dy");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto lastDim = dyRank - 1;
    if (cosShape.GetDim(lastDim) != dyShape.GetDim(lastDim)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "RotaryPositionEmbeddingGrad", "cos and dy",
            std::string(op::ToString(cosShape).GetString()) + " and " + std::string(op::ToString(dyShape).GetString()),
            "The last dim of input cos should be the same as the last dim of input dy");
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (size_t index = 0; index < lastDim; ++index) {
        if (cosShape.GetDim(index) != 1 && cosShape.GetDim(index) != dyShape.GetDim(index)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "RotaryPositionEmbeddingGrad", "cos and dy",
                std::string(op::ToString(cosShape).GetString()) + " and " +
                    std::string(op::ToString(dyShape).GetString()),
                "Each dim of input cos except the last should be 1 or the same as the corresponding dim of dy");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (dx->GetViewShape() != dyShape) {
        OP_LOGE_FOR_INVALID_SHAPE("RotaryPositionEmbeddingGrad", "dx", op::ToString(dx->GetViewShape()).GetString(),
                                  op::ToString(dyShape).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x != nullptr) {
        // dcos/dsin 仅在 x 在场时产出；x 缺席时调用方允许传空占位符
        if (dcos->GetViewShape() != cosShape) {
            OP_LOGE_FOR_INVALID_SHAPE("RotaryPositionEmbeddingGrad", "dcos",
                                      op::ToString(dcos->GetViewShape()).GetString(),
                                      op::ToString(cosShape).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (dsin->GetViewShape() != sinShape) {
            OP_LOGE_FOR_INVALID_SHAPE("RotaryPositionEmbeddingGrad", "dsin",
                                      op::ToString(dsin->GetViewShape()).GetString(),
                                      op::ToString(sinShape).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (x->GetViewShape() != dyShape) {
            OP_LOGE_FOR_INVALID_SHAPE("RotaryPositionEmbeddingGrad", "x", op::ToString(x->GetViewShape()).GetString(),
                                      op::ToString(dyShape).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static inline bool TensorContiguousProcess(const aclTensor*& contiguousTensor, aclOpExecutor* executor)
{
    if (contiguousTensor == nullptr) {
        return true;
    }
    contiguousTensor = l0op::Contiguous(contiguousTensor, executor);
    CHECK_RET(contiguousTensor != nullptr, false);
    return true;
}

static aclnnStatus ValidateParams(const aclTensor* dy, const aclTensor* cos, const aclTensor* sin, const aclTensor* x,
                                  int64_t mode, const aclTensor* dx, const aclTensor* dcos, const aclTensor* dsin)
{
    aclnnStatus ret = ACLNN_SUCCESS;
    // 全部校验仅 regbase（950/960）生效；910B/910_93 保持 master autogen 行为（无首段 shape 校验）
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        ret = CheckDtype(dy, cos, sin, x, dx, dcos, dsin);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckDtype", ret);
            return ret;
        }
        ret = CheckFormat(dy, cos, sin, x, dx, dcos, dsin);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckFormat", ret);
            return ret;
        }
        ret = CheckModeRange(mode);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckModeRange", ret);
            return ret;
        }
        ret = CheckShape(dy, cos, sin, x, dx, dcos, dsin);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckShape", ret);
            return ret;
        }
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus RotaryPositionEmbeddingGradCommonProcess(const aclTensor* dy, const aclTensor* cos,
                                                            const aclTensor* sin, const aclTensor* x, int64_t mode,
                                                            const aclTensor* dx, const aclTensor* dcos,
                                                            const aclTensor* dsin, aclOpExecutor* executor)
{
    const aclTensor* dyProcessed = dy;
    const aclTensor* cosProcessed = cos;
    const aclTensor* sinProcessed = sin;
    const aclTensor* xProcessed = x;
    if (!TensorContiguousProcess(dyProcessed, executor)) {
        LogCheckStep("copying input dy to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(cosProcessed, executor)) {
        LogCheckStep("copying input cos to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(sinProcessed, executor)) {
        LogCheckStep("copying input sin to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(xProcessed, executor)) {
        LogCheckStep("copying input x to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto result =
        l0op::RotaryPositionEmbeddingGrad(dyProcessed, cosProcessed, sinProcessed, xProcessed, mode, executor);
    if (result[0] == nullptr || result[1] == nullptr || result[2] == nullptr) {
        LogCheckStep("building the launch of RotaryPositionEmbeddingGrad", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    // 直接 ViewCopy 进输出 view：非连续输出按 stride 正确写回。
    // x 缺席时 dcos/dsin 无意义（proto 契约），调用方传空占位符，跳过回写。
    const aclTensor* outputs[] = {dx, dcos, dsin};
    size_t outputNum = (x == nullptr) ? 1 : 3;
    for (size_t i = 0; i < outputNum; i++) {
        auto viewCopyResult = l0op::ViewCopy(result[i], outputs[i], executor);
        if (viewCopyResult == nullptr) {
            std::string step = "copying the result to the output with index " + std::to_string(i);
            LogCheckStep(step.c_str(), ACLNN_ERR_INNER_NULLPTR);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnRotaryPositionEmbeddingGradGetWorkspaceSize(const aclTensor* dy, const aclTensor* cos,
                                                             const aclTensor* sin, const aclTensor* xOptional,
                                                             int64_t mode, const aclTensor* dxOut,
                                                             const aclTensor* dcosOut, const aclTensor* dsinOut,
                                                             uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRotaryPositionEmbeddingGrad, DFX_IN(dy, cos, sin, xOptional, mode),
                   DFX_OUT(dxOut, dcosOut, dsinOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        LogCheckStep("creating the op executor", ACLNN_ERR_INNER_CREATE_EXECUTOR);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    OP_CHECK_NULL(dy, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cos, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sin, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dxOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dcosOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dsinOut, return ACLNN_ERR_PARAM_NULLPTR);

    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        auto ret = ValidateParams(dy, cos, sin, xOptional, mode, dxOut, dcosOut, dsinOut);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("ValidateParams", ret);
            return ret;
        }
    }

    auto ret = RotaryPositionEmbeddingGradCommonProcess(dy, cos, sin, xOptional, mode, dxOut, dcosOut, dsinOut,
                                                        uniqueExecutor.get());
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("RotaryPositionEmbeddingGradCommonProcess", ret);
        return ret;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRotaryPositionEmbeddingGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                             aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRotaryPositionEmbeddingGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
