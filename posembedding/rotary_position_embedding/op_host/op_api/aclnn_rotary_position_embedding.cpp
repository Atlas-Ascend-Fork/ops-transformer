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
#include "aclnn_rotary_position_embedding.h"
#include "aclnn_rotary_position_embedding_v2.h"
#include "rotary_position_embedding.h"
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

static aclnnStatus CheckDtype(const aclTensor* x, const aclTensor* cos, const aclTensor* sin, const aclTensor* rotate,
                              const aclTensor* out)
{
    // Keep nullptr handling in the existing preprocessing path. This function is
    // responsible only for validating tensors that are present.
    if (x != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (cos != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(cos, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (sin != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(sin, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (rotate != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(rotate, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (out != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }

    if (x != nullptr && cos != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x, cos, return ACLNN_ERR_PARAM_INVALID);
    }
    if (x != nullptr && sin != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x, sin, return ACLNN_ERR_PARAM_INVALID);
    }
    if (x != nullptr && rotate != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x, rotate, return ACLNN_ERR_PARAM_INVALID);
    }
    if (x != nullptr && out != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x, out, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckFormat(const aclTensor* x, const aclTensor* cos, const aclTensor* sin, const aclTensor* rotate,
                               const aclTensor* out)
{
    // 文档错误码表：format 不在支持范围返回 161002。接受 ND/NCHW/NCDHW——PreProcess
    // 的 Contiguous 归一化按物理布局处理，torch_npu 侧 4D 张量默认格式即 NCHW；
    // 仅拒绝 NZ 等算子与归一化均无法支持的格式
    const aclTensor* tensors[] = {x, cos, sin, rotate, out};
    const char* names[] = {"x", "cos", "sin", "rotate", "out"};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++) {
        if (tensors[i] == nullptr) {
            continue;
        }
        const Format fmt = tensors[i]->GetStorageFormat();
        if (fmt != Format::FORMAT_ND && fmt != Format::FORMAT_NCHW && fmt != Format::FORMAT_NCDHW) {
            OP_LOGE_FOR_INVALID_FORMAT("RotaryPositionEmbedding", names[i], op::ToString(fmt).GetString(),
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
        OP_LOGE_FOR_INVALID_VALUE("RotaryPositionEmbedding", "mode", std::to_string(mode).c_str(),
                                  "0(half), 1(interleave), 2(quarter) or 3(half-interleave)");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const aclTensor* x, const aclTensor* cos, const aclTensor* sin, const aclTensor* out)
{
    const auto xShape = x->GetViewShape();
    const auto cosShape = cos->GetViewShape();
    const auto sinShape = sin->GetViewShape();
    const auto outShape = out->GetViewShape();

    if (cosShape != sinShape) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "RotaryPositionEmbedding", "sin, cos",
            std::string(op::ToString(sinShape).GetString()) + ", " + std::string(op::ToString(cosShape).GetString()),
            "the shapes of sin and cos must be equal");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (xShape != outShape) {
        OP_LOGE_FOR_INVALID_SHAPE("RotaryPositionEmbedding", "out", op::ToString(outShape).GetString(),
                                  op::ToString(xShape).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (xShape.GetDimNum() != cosShape.GetDimNum()) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("RotaryPositionEmbedding", "cos", op::ToString(cosShape).GetString(),
                                              "the same rank as x " + std::string(op::ToString(xShape).GetString()));
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto dimNum = xShape.GetDimNum();
    if (dimNum == 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("RotaryPositionEmbedding", "x", op::ToString(xShape).GetString(),
                                              "at least one dimension");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto lastDim = dimNum - 1;
    if (xShape.GetDim(lastDim) != cosShape.GetDim(lastDim)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "RotaryPositionEmbedding", "cos", op::ToString(cosShape).GetString(),
            "the same D dimension as x " + std::string(op::ToString(xShape).GetString()));
        return ACLNN_ERR_PARAM_INVALID;
    }

    for (size_t index = 0; index < lastDim; ++index) {
        if (cosShape.GetDim(index) != 1 && cosShape.GetDim(index) != xShape.GetDim(index)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                "RotaryPositionEmbedding", "cos", op::ToString(cosShape).GetString(),
                "each non-last dimension equal to 1 or the corresponding dimension of x " +
                    std::string(op::ToString(xShape).GetString()));
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static inline bool TensorContiguousProcess(const aclTensor*& contiguousTensor, aclOpExecutor* executor)
{
    if (contiguousTensor == nullptr) {
        OP_LOGD("RotaryPositionEmbedding no need to do contiguous process.");
        return true;
    }

    contiguousTensor = l0op::Contiguous(contiguousTensor, executor);
    CHECK_RET(contiguousTensor != nullptr, false);
    return true;
}

// mode=2(quarter)、mode=3(interleave-half) 仅 Ascend 950 支持。
// Atlas A2/A3 等非 950 平台若传入这两个值，内核侧无对应实现，结果会按 half(mode=0) 计算。
// 为避免静默语义偏差，在此打 warning；不返回错误码，以保持既有调用兼容。
static void CheckModeSupportAndWarn(int64_t mode)
{
    constexpr int64_t MODE_QUARTER = 2;
    constexpr int64_t MODE_INTERLEAVE_HALF = 3;
    if (mode != MODE_QUARTER && mode != MODE_INTERLEAVE_HALF) {
        return;
    }
    // 与文档一致：2/3 仅 Ascend 950PR&950DT（DAV_3510 / regbase）支持
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        return;
    }
    OP_LOGW("RotaryPositionEmbedding: mode=%ld is not supported on the current platform "
            "(2=quarter, 3=interleave-half are only supported on Ascend 950PR&950DT). "
            "The call still returns success, but the result is computed with half (mode=0) "
            "semantics and does not match the requested mode.",
            mode);
}

static aclnnStatus PreProcess(const aclTensor*& x, const aclTensor*& cos, const aclTensor*& sin,
                              const aclTensor*& rotate, aclOpExecutor* executor)
{
    if (!TensorContiguousProcess(x, executor)) {
        LogCheckStep("copying input x to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(cos, executor)) {
        LogCheckStep("copying input cos to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(sin, executor)) {
        LogCheckStep("copying input sin to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (!TensorContiguousProcess(rotate, executor)) {
        LogCheckStep("copying input rotate to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ValidateParams(const aclTensor* x, const aclTensor* cos, const aclTensor* sin,
                                  const aclTensor* rotate, int64_t mode, const aclTensor* out)
{
    // 调用方保证 regbase（950/960）。CheckDtype 为 master 既有校验；CheckFormat/CheckModeRange
    // 为本次新增校验（master 无），CheckShape 为 master 既有校验。
    aclnnStatus ret = ACLNN_SUCCESS;
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        ret = CheckDtype(x, cos, sin, rotate, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckDtype", ret);
            return ret;
        }
    }
    ret = CheckFormat(x, cos, sin, rotate, out);
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("CheckFormat", ret);
        return ret;
    }
    ret = CheckModeRange(mode);
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("CheckModeRange", ret);
        return ret;
    }
    CheckModeSupportAndWarn(mode);

    ret = CheckShape(x, cos, sin, out);
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("CheckShape", ret);
        return ret;
    }
    return ACLNN_SUCCESS;
}

// 非 A5 的 master 校验集：CheckDtype(regbase 门控) + mode warn + CheckShape，
// 无 CheckFormat/CheckModeRange（master 无此二项）
static aclnnStatus ValidateParamsLegacy(const aclTensor* x, const aclTensor* cos, const aclTensor* sin,
                                        const aclTensor* rotate, int64_t mode, const aclTensor* out)
{
    aclnnStatus ret = ACLNN_SUCCESS;
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        ret = CheckDtype(x, cos, sin, rotate, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("CheckDtype", ret);
            return ret;
        }
    }
    CheckModeSupportAndWarn(mode);
    ret = CheckShape(x, cos, sin, out);
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("CheckShape", ret);
        return ret;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus RotaryPositionEmbeddingCommonProcess(const aclTensor* x, const aclTensor* cos, const aclTensor* sin,
                                                        const aclTensor* rotate, int64_t mode, aclTensor* out,
                                                        aclOpExecutor* executor)
{
    const aclTensor* xProcessed = x;
    const aclTensor* cosProcessed = cos;
    const aclTensor* sinProcessed = sin;
    const aclTensor* rotateProcessed = rotate;

    aclnnStatus ret = PreProcess(xProcessed, cosProcessed, sinProcessed, rotateProcessed, executor);
    if (ret != ACLNN_SUCCESS) {
        LogCheckStep("PreProcess", ret);
        return ret;
    }

    auto result =
        l0op::RotaryPositionEmbedding(xProcessed, cosProcessed, sinProcessed, rotateProcessed, mode, executor);
    if (result == nullptr) {
        LogCheckStep("building the launch of RotaryPositionEmbedding", ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        // regbase（950/960）：直接 ViewCopy 进 out 的 view，非连续 out 按 stride 正确写回（2643）
        auto viewCopyResult = l0op::ViewCopy(result, out, executor);
        if (viewCopyResult == nullptr) {
            LogCheckStep("copying the result to output out", ACLNN_ERR_INNER_NULLPTR);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    } else {
        // 非 regbase：保持 master 行为（经 Contiguous 中转）
        auto outContiguous = l0op::Contiguous(out, executor);
        if (outContiguous == nullptr) {
            LogCheckStep("copying output out to a contiguous tensor", ACLNN_ERR_INNER_NULLPTR);
            return ACLNN_ERR_INNER_NULLPTR;
        }
        auto viewCopyResult = l0op::ViewCopy(result, outContiguous, executor);
        if (viewCopyResult == nullptr) {
            LogCheckStep("copying the result to the contiguous copy of output out", ACLNN_ERR_INNER_NULLPTR);
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    return ACLNN_SUCCESS;
}

} // namespace

/* v1 interface - rotate parameter is implicitly nullptr */
aclnnStatus aclnnRotaryPositionEmbeddingGetWorkspaceSize(const aclTensor* x, const aclTensor* cos, const aclTensor* sin,
                                                         int64_t mode, aclTensor* out, uint64_t* workspaceSize,
                                                         aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRotaryPositionEmbedding, DFX_IN(x, cos, sin, mode), DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        LogCheckStep("creating the op executor", ACLNN_ERR_INNER_CREATE_EXECUTOR);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cos, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sin, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    const aclTensor* rotate = nullptr; // v1接口不支持rotate参数
    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        // regbase（950/960）：校验先于空 out 短路——空 out 也要完成 dtype/format/shape/mode 校验
        auto ret = ValidateParams(x, cos, sin, rotate, mode, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("ValidateParams", ret);
            return ret;
        }
        if (out->IsEmpty()) {
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
        ret = RotaryPositionEmbeddingCommonProcess(x, cos, sin, rotate, mode, out, uniqueExecutor.get());
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("RotaryPositionEmbeddingCommonProcess", ret);
            return ret;
        }
    } else {
        // 非 regbase：master 顺序——空 out 先短路，legacy 校验随后
        if (out->IsEmpty()) {
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
        auto ret = ValidateParamsLegacy(x, cos, sin, rotate, mode, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("ValidateParamsLegacy", ret);
            return ret;
        }
        ret = RotaryPositionEmbeddingCommonProcess(x, cos, sin, rotate, mode, out, uniqueExecutor.get());
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("RotaryPositionEmbeddingCommonProcess", ret);
            return ret;
        }
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRotaryPositionEmbedding(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRotaryPositionEmbedding);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

/* v2 interface - supports rotate parameter */
aclnnStatus aclnnRotaryPositionEmbeddingV2GetWorkspaceSize(const aclTensor* x, const aclTensor* cos,
                                                           const aclTensor* sin, int64_t mode, const aclTensor* rotate,
                                                           aclTensor* out, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRotaryPositionEmbeddingV2, DFX_IN(x, cos, sin, mode, rotate), DFX_OUT(out));

    if (rotate != nullptr) {
        CHECK_COND(op::GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201, ACLNN_ERR_PARAM_INVALID,
                   "the rotate parameter is only supported on Ascend910B/Ascend910_93, "
                   "please pass nullptr for rotate");
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        LogCheckStep("creating the op executor", ACLNN_ERR_INNER_CREATE_EXECUTOR);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }

    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cos, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sin, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    if (Ops::Transformer::AclnnUtil::IsRegbase()) {
        // regbase（950/960）：校验先于空 out 短路——空 out 也要完成 dtype/format/shape/mode 校验
        auto ret = ValidateParams(x, cos, sin, rotate, mode, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("ValidateParams", ret);
            return ret;
        }
        if (out->IsEmpty()) {
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
        ret = RotaryPositionEmbeddingCommonProcess(x, cos, sin, rotate, mode, out, uniqueExecutor.get());
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("RotaryPositionEmbeddingCommonProcess", ret);
            return ret;
        }
    } else {
        // 非 regbase：master 顺序——空 out 先短路，legacy 校验随后
        if (out->IsEmpty()) {
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
        auto ret = ValidateParamsLegacy(x, cos, sin, rotate, mode, out);
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("ValidateParamsLegacy", ret);
            return ret;
        }
        ret = RotaryPositionEmbeddingCommonProcess(x, cos, sin, rotate, mode, out, uniqueExecutor.get());
        if (ret != ACLNN_SUCCESS) {
            LogCheckStep("RotaryPositionEmbeddingCommonProcess", ret);
            return ret;
        }
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRotaryPositionEmbeddingV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRotaryPositionEmbeddingV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
