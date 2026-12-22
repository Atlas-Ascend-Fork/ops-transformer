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
 * \file aclnn_qkv_rms_norm_rope_cache.cpp
 * \brief
 */

#include "aclnn_qkv_rms_norm_rope_cache.h"
#include "qkv_rms_norm_rope_cache.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace qkv_rms_norm_rope_cache {
static inline bool CheckNotNull(const aclTensor* qkv, const aclTensor* qGamma, const aclTensor* kGamma,
                                const aclTensor* cos, const aclTensor* sin, const aclTensor* index, aclTensor* qOut,
                                aclTensor* kCache, aclTensor* vCache, const aclIntArray* qkvSize,
                                const aclIntArray* headNums)
{
    OP_CHECK_NULL(qkv, return false);
    OP_CHECK_NULL(qGamma, return false);
    OP_CHECK_NULL(kGamma, return false);
    OP_CHECK_NULL(cos, return false);
    OP_CHECK_NULL(sin, return false);
    OP_CHECK_NULL(index, return false);
    OP_CHECK_NULL(qOut, return false);
    OP_CHECK_NULL(kCache, return false);
    OP_CHECK_NULL(vCache, return false);
    OP_CHECK_NULL(qkvSize, return false);
    OP_CHECK_NULL(headNums, return false);
    return true;
}

static const std::initializer_list<op::DataType> QKV_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                           op::DataType::DT_BF16};

// arch35(A5) 前置校验 dtype，非法入参在 GetWorkspaceSize 阶段返回 161002
static bool CheckA5DtypeValid(const aclTensor* qkv, const aclTensor* qGamma, const aclTensor* kGamma,
                              const aclTensor* cos, const aclTensor* sin, const aclTensor* index, const aclTensor* qOut,
                              const aclTensor* kCache, const aclTensor* vCache, const aclTensor* kScaleOptional,
                              const aclTensor* vScaleOptional, const aclTensor* kOffsetOptional,
                              const aclTensor* vOffsetOptional, const aclTensor* qOutBeforeQuant,
                              const aclTensor* kOutBeforeQuant, const aclTensor* vOutBeforeQuant)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(qkv, QKV_DTYPE_SUPPORT_LIST, return false);
    const DataType qkvDtype = qkv->GetDataType();

    OP_CHECK_DTYPE_NOT_MATCH(qGamma, qkvDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(kGamma, qkvDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(cos, qkvDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(sin, qkvDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(qOut, qkvDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(index, DataType::DT_INT64, return false);

    OP_CHECK(
        kCache->GetDataType() == qkvDtype || kCache->GetDataType() == DataType::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "QkvRmsNormRopeCache", "kCache", op::ToString(kCache->GetDataType()).GetString(),
            std::string("kCache dtype must be int8 or the same as qkv (") + op::ToString(qkvDtype).GetString() + ")"),
        return false);
    OP_CHECK(
        vCache->GetDataType() == qkvDtype || vCache->GetDataType() == DataType::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "QkvRmsNormRopeCache", "vCache", op::ToString(vCache->GetDataType()).GetString(),
            std::string("vCache dtype must be int8 or the same as qkv (") + op::ToString(qkvDtype).GetString() + ")"),
        return false);

    OP_CHECK(kScaleOptional == nullptr || kScaleOptional->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE_FOR_INVALID_DTYPE("QkvRmsNormRopeCache", "kScale",
                                       op::ToString(kScaleOptional->GetDataType()).GetString(), "float32"),
             return false);
    OP_CHECK(vScaleOptional == nullptr || vScaleOptional->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE_FOR_INVALID_DTYPE("QkvRmsNormRopeCache", "vScale",
                                       op::ToString(vScaleOptional->GetDataType()).GetString(), "float32"),
             return false);
    OP_CHECK(kOffsetOptional == nullptr || kOffsetOptional->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE_FOR_INVALID_DTYPE("QkvRmsNormRopeCache", "kOffset",
                                       op::ToString(kOffsetOptional->GetDataType()).GetString(), "float32"),
             return false);
    OP_CHECK(vOffsetOptional == nullptr || vOffsetOptional->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE_FOR_INVALID_DTYPE("QkvRmsNormRopeCache", "vOffset",
                                       op::ToString(vOffsetOptional->GetDataType()).GetString(), "float32"),
             return false);

    OP_CHECK(
        qOutBeforeQuant == nullptr || qOutBeforeQuant->GetDataType() == qkvDtype,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "QkvRmsNormRopeCache", "qOutBeforeQuant", op::ToString(qOutBeforeQuant->GetDataType()).GetString(),
            std::string("qOutBeforeQuant dtype must be the same as qkv (") + op::ToString(qkvDtype).GetString() + ")"),
        return false);
    OP_CHECK(
        kOutBeforeQuant == nullptr || kOutBeforeQuant->GetDataType() == qkvDtype,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "QkvRmsNormRopeCache", "kOutBeforeQuant", op::ToString(kOutBeforeQuant->GetDataType()).GetString(),
            std::string("kOutBeforeQuant dtype must be the same as qkv (") + op::ToString(qkvDtype).GetString() + ")"),
        return false);
    OP_CHECK(
        vOutBeforeQuant == nullptr || vOutBeforeQuant->GetDataType() == qkvDtype,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "QkvRmsNormRopeCache", "vOutBeforeQuant", op::ToString(vOutBeforeQuant->GetDataType()).GetString(),
            std::string("vOutBeforeQuant dtype must be the same as qkv (") + op::ToString(qkvDtype).GetString() + ")"),
        return false);
    return true;
}

// arch35(A5)：此处仅拦截空 Tensor。
static bool CheckSizeValid(const aclTensor* tensor, const char* name)
{
    if (tensor == nullptr) {
        return true;
    }
    OP_CHECK(tensor->Numel() > 0,
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("QkvRmsNormRopeCache", name, "empty tensor",
                                                   std::string("Tensor ") + name + " must not be empty"),
             return false);
    return true;
}

static bool CheckA5FormatAndSizeValid(const aclTensor* qkv, const aclTensor* qGamma, const aclTensor* kGamma,
                                      const aclTensor* cos, const aclTensor* sin, const aclTensor* index,
                                      const aclTensor* qOut, const aclTensor* kCache, const aclTensor* vCache,
                                      const aclTensor* kScaleOptional, const aclTensor* vScaleOptional,
                                      const aclTensor* kOffsetOptional, const aclTensor* vOffsetOptional,
                                      const aclTensor* qOutBeforeQuant, const aclTensor* kOutBeforeQuant,
                                      const aclTensor* vOutBeforeQuant)
{
    OP_CHECK(qkv->GetViewShape().GetDimNum() == 2U,
             OP_LOGE_FOR_INVALID_SHAPEDIM("QkvRmsNormRopeCache", "qkv", std::to_string(qkv->GetViewShape().GetDimNum()),
                                          "2D"),
             return false);
    // clang-format off
    const aclTensor* tensors[] = {qkv, qGamma, kGamma, cos, sin, index, qOut, kCache, vCache,
                                  kScaleOptional, vScaleOptional, kOffsetOptional, vOffsetOptional,
                                  qOutBeforeQuant, kOutBeforeQuant, vOutBeforeQuant};
    static const char* const names[] = {"qkv", "qGamma", "kGamma", "cos", "sin", "index", "qOut", "kCache",
                                        "vCache", "kScale", "vScale", "kOffset", "vOffset",
                                        "qOutBeforeQuant", "kOutBeforeQuant", "vOutBeforeQuant"};
    // clang-format on
    for (size_t i = 0U; i < sizeof(tensors) / sizeof(tensors[0]); ++i) {
        if (!CheckSizeValid(tensors[i], names[i])) {
            return false;
        }
    }
    return true;
}

static bool CheckA5AttrSizeValid(const aclIntArray* qkvSize, const aclIntArray* headNums)
{
    uint64_t qkvSizeLen = 0U;
    uint64_t headNumsLen = 0U;
    aclGetIntArraySize(qkvSize, &qkvSizeLen);
    aclGetIntArraySize(headNums, &headNumsLen);
    OP_CHECK(qkvSizeLen == 4U,
             OP_LOGE_FOR_INVALID_LISTSIZE("QkvRmsNormRopeCache", "qkvSize", std::to_string(qkvSizeLen), "4"),
             return false);
    OP_CHECK(headNumsLen == 3U,
             OP_LOGE_FOR_INVALID_LISTSIZE("QkvRmsNormRopeCache", "headNums", std::to_string(headNumsLen), "3"),
             return false);
    return true;
}
} // namespace qkv_rms_norm_rope_cache

aclnnStatus aclnnQkvRmsNormRopeCacheGetWorkspaceSize(
    const aclTensor* qkv, const aclTensor* qGamma, const aclTensor* kGamma, const aclTensor* cos, const aclTensor* sin,
    const aclTensor* index, aclTensor* qOut, aclTensor* kCache, aclTensor* vCache, const aclTensor* kScaleOptional,
    const aclTensor* vScaleOptional, const aclTensor* kOffsetOptional, const aclTensor* vOffsetOptional,
    const aclIntArray* qkvSize, const aclIntArray* headNums, double epsilon, char* cacheModeOptional,
    const aclTensor* qOutBeforeQuant, const aclTensor* kOutBeforeQuant, const aclTensor* vOutBeforeQuant,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnQkvRmsNormRopeCache,
                   DFX_IN(qkv, qGamma, kGamma, cos, sin, index, qOut, kCache, vCache, kScaleOptional, vScaleOptional,
                          kOffsetOptional, vOffsetOptional, qkvSize, headNums, epsilon, cacheModeOptional),
                   DFX_OUT(qOut, kCache, vCache, qOutBeforeQuant, kOutBeforeQuant, vOutBeforeQuant));

    // 固定写法，参数检查
    auto ret = qkv_rms_norm_rope_cache::CheckNotNull(qkv, qGamma, kGamma, cos, sin, index, qOut, kCache, vCache,
                                                     qkvSize, headNums);

    CHECK_RET(ret, ACLNN_ERR_PARAM_NULLPTR);

    const bool isOutputQkv = qOutBeforeQuant != nullptr;
    if (isOutputQkv != (kOutBeforeQuant != nullptr) || isOutputQkv != (vOutBeforeQuant != nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Before-quant outputs must all be provided or all be null.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // arch35 regbase 家族(A5/950 与 960DT/960PR 同内核):dtype 非法在 GetWorkspaceSize 阶段直接返回 161002;
    const auto curNpuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    const bool isRegbase =
        curNpuArch == Ops::Base::DAV_3510 || curNpuArch == Ops::Base::DAV_9201 || curNpuArch == Ops::Base::DAV_9202;
    if (isRegbase) {
        const bool paramValid =
            qkv_rms_norm_rope_cache::CheckA5DtypeValid(qkv, qGamma, kGamma, cos, sin, index, qOut, kCache, vCache,
                                                       kScaleOptional, vScaleOptional, kOffsetOptional, vOffsetOptional,
                                                       qOutBeforeQuant, kOutBeforeQuant, vOutBeforeQuant) &&
            qkv_rms_norm_rope_cache::CheckA5FormatAndSizeValid(
                qkv, qGamma, kGamma, cos, sin, index, qOut, kCache, vCache, kScaleOptional, vScaleOptional,
                kOffsetOptional, vOffsetOptional, qOutBeforeQuant, kOutBeforeQuant, vOutBeforeQuant) &&
            qkv_rms_norm_rope_cache::CheckA5AttrSizeValid(qkvSize, headNums);
        if (!paramValid) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        const auto& qkvShape = qkv->GetViewShape();
        const auto& cosShape = cos->GetViewShape();
        const auto& sinShape = sin->GetViewShape();
        if (qkvShape.GetDimNum() != 2 || cosShape.GetDimNum() != 2 || sinShape.GetDimNum() != 2 ||
            cosShape.GetDim(0) != qkvShape.GetDim(0) || sinShape.GetDim(0) != qkvShape.GetDim(0)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Cos and sin must be rank-2 tensors with one row per QKV token.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，将输入self转换成连续的tensor
    auto qkvContiguous = l0op::Contiguous(qkv, uniqueExecutor.get());
    CHECK_RET(qkvContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto qGammaContiguous = l0op::Contiguous(qGamma, uniqueExecutor.get());
    CHECK_RET(qGammaContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto kGammaContiguous = l0op::Contiguous(kGamma, uniqueExecutor.get());
    CHECK_RET(kGammaContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto cosContiguous = l0op::Contiguous(cos, uniqueExecutor.get());
    CHECK_RET(cosContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto sinContiguous = l0op::Contiguous(sin, uniqueExecutor.get());
    CHECK_RET(sinContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto indexContiguous = l0op::Contiguous(index, uniqueExecutor.get());
    CHECK_RET(indexContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    // 原地输出（qOut/kCache/vCache）支持非连续视图：Contiguous 遇到非连续张量会新分配
    // 连续临时张量，kernel 的结果落在临时张量上。必须保留调用方原始视图，计算结束后
    // ViewCopy 写回，否则非连续输出槽位的数值会整槽丢失（调用方缓冲区保持初值）。
    const aclTensor* qOutOrigin = qOut;
    const aclTensor* kCacheOrigin = kCache;
    const aclTensor* vCacheOrigin = vCache;
    auto qOutContiguous = l0op::Contiguous(qOut, uniqueExecutor.get());
    CHECK_RET(qOutContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    qOut = const_cast<aclTensor*>(qOutContiguous);
    auto kCacheContiguous = l0op::Contiguous(kCache, uniqueExecutor.get());
    CHECK_RET(kCacheContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    kCache = const_cast<aclTensor*>(kCacheContiguous);
    auto vCacheContiguous = l0op::Contiguous(vCache, uniqueExecutor.get());
    CHECK_RET(vCacheContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    vCache = const_cast<aclTensor*>(vCacheContiguous);

    // 固定写法，可选输入转成连续的tensor
    const aclTensor* kScaleContiguous = nullptr;
    const aclTensor* kOffsetContiguous = nullptr;
    const aclTensor* vScaleContiguous = nullptr;
    const aclTensor* vOffsetContiguous = nullptr;
    if (kScaleOptional != nullptr) {
        kScaleContiguous = l0op::Contiguous(kScaleOptional, uniqueExecutor.get());
        CHECK_RET(kScaleContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    }
    if (kOffsetOptional != nullptr) {
        kOffsetContiguous = l0op::Contiguous(kOffsetOptional, uniqueExecutor.get());
        CHECK_RET(kOffsetContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    }
    if (vScaleOptional != nullptr) {
        vScaleContiguous = l0op::Contiguous(vScaleOptional, uniqueExecutor.get());
        CHECK_RET(vScaleContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    }
    if (vOffsetOptional != nullptr) {
        vOffsetContiguous = l0op::Contiguous(vOffsetOptional, uniqueExecutor.get());
        CHECK_RET(vOffsetContiguous != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    }

    auto qkvRmsNormRopeCacheResult = std::tuple<aclTensor*, aclTensor*, aclTensor*>(nullptr, nullptr, nullptr);

    // 调用v3版本的l0接口进行计算
    qkvRmsNormRopeCacheResult = l0op::QkvRmsNormRopeCache(
        qkvContiguous, qGammaContiguous, kGammaContiguous, cosContiguous, sinContiguous, indexContiguous, qOut, kCache,
        vCache, kScaleContiguous, vScaleContiguous, kOffsetContiguous, vOffsetContiguous, qkvSize, headNums, epsilon,
        cacheModeOptional, isOutputQkv, uniqueExecutor.get());
    auto [qOutBeforeQuant_, kOutBeforeQuant_, vOutBeforeQuant_] = qkvRmsNormRopeCacheResult;
    // L0 在"推理/下发失败"与"isOutputQkv=false 正常不输出"两种情况下都返回全空三元组，
    // 单看返回值无法区分。本段已知道调用方期望(isOutputQkv)：期望输出却拿到全空,
    // 只可能是 L0 失败,按文档承诺返回 161002,避免非法输入得到 ACLNN_SUCCESS。
    if (isRegbase && isOutputQkv && (qOutBeforeQuant_ == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "QkvRmsNormRopeCache failed: before_quant outputs are empty.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    bool checkBeforeQuantOut =
        ((qOutBeforeQuant_ != nullptr) && (kOutBeforeQuant_ != nullptr) && (vOutBeforeQuant_ != nullptr)) ||
        ((qOutBeforeQuant_ == nullptr) && (kOutBeforeQuant_ == nullptr) && (vOutBeforeQuant_ == nullptr));
    CHECK_RET(checkBeforeQuantOut == true, ACLNN_ERR_INNER_NULLPTR);

    bool hasBeforeQuantOut = qOutBeforeQuant_ != nullptr ? true : false;

    if (hasBeforeQuantOut) {
        auto viewCopyQOutBeforeQuantResult = l0op::ViewCopy(qOutBeforeQuant_, qOutBeforeQuant, uniqueExecutor.get());
        CHECK_RET(viewCopyQOutBeforeQuantResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyKOutBeforeQuantResult = l0op::ViewCopy(kOutBeforeQuant_, kOutBeforeQuant, uniqueExecutor.get());
        CHECK_RET(viewCopyKOutBeforeQuantResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyVOutBeforeQuantOutResult = l0op::ViewCopy(vOutBeforeQuant_, vOutBeforeQuant, uniqueExecutor.get());
        CHECK_RET(viewCopyVOutBeforeQuantOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 原地输出为非连续视图时，把连续临时张量的计算结果写回调用方原始视图。
    // 连续输入下 Contiguous 原样返回（指针相同），无需额外拷贝。
    if (qOutContiguous != qOutOrigin) {
        auto viewCopyQOutResult = l0op::ViewCopy(qOutContiguous, qOutOrigin, uniqueExecutor.get());
        CHECK_RET(viewCopyQOutResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (kCacheContiguous != kCacheOrigin) {
        auto viewCopyKCacheResult = l0op::ViewCopy(kCacheContiguous, kCacheOrigin, uniqueExecutor.get());
        CHECK_RET(viewCopyKCacheResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (vCacheContiguous != vCacheOrigin) {
        auto viewCopyVCacheResult = l0op::ViewCopy(vCacheContiguous, vCacheOrigin, uniqueExecutor.get());
        CHECK_RET(viewCopyVCacheResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQkvRmsNormRopeCache(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQkvRmsNormRopeCache);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
