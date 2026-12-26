/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_scatter_pa_cache.h"

#include <cstring>
#include <new>
#include "common/include/op_host/op_const_def_transformer.h"

#include "scatter_pa_cache.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "log/log.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

static constexpr const char* kOpName = "aclnnScatterPaCache";

static const std::initializer_list<op::DataType> KEY_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT,       DataType::DT_FLOAT16,    DataType::DT_BF16,        DataType::DT_INT8,
    DataType::DT_UINT8,       DataType::DT_INT16,      DataType::DT_UINT16,      DataType::DT_INT32,
    DataType::DT_UINT32,      DataType::DT_HIFLOAT8,   DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E4M3FN,
    DataType::DT_FLOAT4_E2M1, DataType::DT_FLOAT4_E1M2};

static const std::initializer_list<op::DataType> INDEX_DTYPE_SUPPORT_LIST = {DataType::DT_INT32, DataType::DT_INT64};

static constexpr int64_t KEY_DIM_NUM_NORMAL = 3;     // scenario 1: 3D key, scatter-only
static constexpr int64_t KEY_DIM_NUM_COMPRESSED = 4; // scenario 2/3: 4D key, including compressed segment

static aclnnStatus CheckNullptr(const aclTensor* key, const aclTensor* keyCacheRef, const aclTensor* slotMapping,
                                const uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (key == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "key");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (keyCacheRef == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "keyCacheRef");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (slotMapping == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "slotMapping");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(kOpName, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtypeValid(const aclTensor* key, const aclTensor* keyCacheRef, const aclTensor* slotMapping,
                                   const aclTensor* compressLensOptional, const aclTensor* compressSeqOffsetOptional,
                                   const aclTensor* seqLensOptional)
{
    if (!CheckType(key->GetDataType(), KEY_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "key", op::ToString(key->GetDataType()).GetString(),
                                              std::string("The dtype of key must be within the range ") +
                                                  op::ToString(KEY_DTYPE_SUPPORT_LIST).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckType(keyCacheRef->GetDataType(), KEY_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "keyCacheRef",
                                              op::ToString(keyCacheRef->GetDataType()).GetString(),
                                              std::string("The dtype of keyCacheRef must be within the range ") +
                                                  op::ToString(KEY_DTYPE_SUPPORT_LIST).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckType(slotMapping->GetDataType(), INDEX_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "slotMapping",
                                              op::ToString(slotMapping->GetDataType()).GetString(),
                                              std::string("The dtype of slotMapping must be within the range ") +
                                                  op::ToString(INDEX_DTYPE_SUPPORT_LIST).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto keyDtype = key->GetDataType();
    auto keyCacheDtype = keyCacheRef->GetDataType();
    if (keyDtype != keyCacheDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(kOpName, "key, keyCacheRef",
                                               (op::ToString(DataType(keyDtype)).GetString() + std::string(", ") +
                                                op::ToString(DataType(keyCacheDtype)).GetString())
                                                   .c_str(),
                                               "The data type of key and keyCacheRef must be equal");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto slotMappingDtype = slotMapping->GetDataType();
    if (compressLensOptional != nullptr && compressLensOptional->GetDataType() != slotMappingDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            kOpName, "slotMapping, compressLensOptional",
            (op::ToString(DataType(slotMappingDtype)).GetString() + std::string(", ") +
             op::ToString(DataType(compressLensOptional->GetDataType())).GetString())
                .c_str(),
            "The data type of slotMapping and compressLensOptional must be equal");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (compressSeqOffsetOptional != nullptr && compressSeqOffsetOptional->GetDataType() != slotMappingDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            kOpName, "slotMapping, compressSeqOffsetOptional",
            (op::ToString(DataType(slotMappingDtype)).GetString() + std::string(", ") +
             op::ToString(DataType(compressSeqOffsetOptional->GetDataType())).GetString())
                .c_str(),
            "The data type of slotMapping and compressSeqOffsetOptional must be equal");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (seqLensOptional != nullptr && seqLensOptional->GetDataType() != slotMappingDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            kOpName, "slotMapping, seqLensOptional",
            (op::ToString(DataType(slotMappingDtype)).GetString() + std::string(", ") +
             op::ToString(DataType(seqLensOptional->GetDataType())).GetString())
                .c_str(),
            "The data type of slotMapping and seqLensOptional must be equal");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const aclTensor* key)
{
    auto keyDimNum = key->GetViewShape().GetDimNum();
    if (keyDimNum != KEY_DIM_NUM_NORMAL && keyDimNum != KEY_DIM_NUM_COMPRESSED) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(kOpName, "key", std::to_string(keyDimNum).c_str(),
                                                 "The dim num of key must be 3 or 4");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckCacheMode(const char* cacheModeOptional)
{
    if (cacheModeOptional == nullptr || strcmp(cacheModeOptional, "") == 0 || strcmp(cacheModeOptional, "Norm") == 0) {
        return ACLNN_SUCCESS;
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "cacheModeOptional", cacheModeOptional,
                                          "The cacheModeOptional must be one of '' , 'Norm'.");
    return ACLNN_ERR_PARAM_INVALID;
}

// for tiling: same as ScatterPaKvCacheTiling::IsAxesContiguous:
// check strides by axis from startAxis to endAxis, axes with size == 1 are skipped
static bool IsAxesContiguous(const aclTensor* tensor, int64_t startAxis, int64_t endAxis)
{
    if (tensor == nullptr || startAxis < 0 || endAxis < 0 || startAxis >= endAxis) {
        return false;
    }

    auto viewShape = tensor->GetViewShape();
    auto viewStrides = tensor->GetViewStrides();
    int64_t dimNum = viewShape.GetDimNum();
    if (endAxis > dimNum) {
        return false;
    }

    int64_t validStride = 1;
    for (int64_t i = endAxis - 1; i >= startAxis; i--) {
        if (viewShape.GetDim(i) == 1) {
            continue;
        }
        if (viewStrides[i] != validStride) {
            return false;
        }
        validStride *= viewShape.GetDim(i);
    }
    return true;
}

static bool IsLastAxisContiguous(const aclTensor* tensor)
{
    if (tensor == nullptr) {
        return false;
    }

    auto viewShape = tensor->GetViewShape();
    auto viewStrides = tensor->GetViewStrides();
    int64_t dimNum = viewShape.GetDimNum();
    if (dimNum < 1) {
        return false;
    }

    return viewStrides[dimNum - 1] == 1;
}

// In non-contiguous cases, key/keyCacheRef must be contiguous along the trailing axis, consistent with tiling.
static bool IsSupportNonContiguous(const aclTensor* key, const aclTensor* keyCacheRef)
{
    if (!IsLastAxisContiguous(key) || !IsLastAxisContiguous(keyCacheRef)) {
        return false;
    }

    int64_t keyDimNum = key->GetViewShape().GetDimNum();
    int64_t keyCacheDimNum = keyCacheRef->GetViewShape().GetDimNum();
    bool anyNonContiguous = !IsAxesContiguous(key, 0, keyDimNum) || !IsAxesContiguous(keyCacheRef, 0, keyCacheDimNum);
    return anyNonContiguous;
}

static aclnnStatus ProcessNonContiguous(const aclTensor* key, aclTensor* keyCacheRef, const aclTensor* slotMapping,
                                        const aclTensor* compressLensOptional,
                                        const aclTensor* compressSeqOffsetOptional, const aclTensor* seqLensOptional,
                                        char* cacheModeOptional, uint64_t* workspaceSize, aclOpExecutor** executor,
                                        UniqueExecutor& uniqueExecutor)
{
    // For key/keyCacheRef with a contiguous trailing dimension, preserve the original stride via CreateView so that
    // the kernel can perform zero-copy R/W using view stride.
    auto keyView = uniqueExecutor->CreateView(key, key->GetViewShape(), key->GetStorageShape(), key->GetViewStrides(),
                                              key->GetViewOffset());
    CHECK_RET(keyView != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto keyCacheView =
        uniqueExecutor->CreateView(keyCacheRef, keyCacheRef->GetViewShape(), keyCacheRef->GetStorageShape(),
                                   keyCacheRef->GetViewStrides(), keyCacheRef->GetViewOffset());
    CHECK_RET(keyCacheView != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto slotMappingContiguous = l0op::Contiguous(slotMapping, uniqueExecutor.get());
    CHECK_RET(slotMappingContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto compressLensContiguous = compressLensOptional;
    if (compressLensOptional != nullptr) {
        compressLensContiguous = l0op::Contiguous(compressLensOptional, uniqueExecutor.get());
        CHECK_RET(compressLensContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto compressSeqOffsetContiguous = compressSeqOffsetOptional;
    if (compressSeqOffsetOptional != nullptr) {
        compressSeqOffsetContiguous = l0op::Contiguous(compressSeqOffsetOptional, uniqueExecutor.get());
        CHECK_RET(compressSeqOffsetContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto seqLensContiguous = seqLensOptional;
    if (seqLensOptional != nullptr) {
        seqLensContiguous = l0op::Contiguous(seqLensOptional, uniqueExecutor.get());
        CHECK_RET(seqLensContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto scatterResult = l0op::ScatterPaCache(keyView, const_cast<aclTensor*>(keyCacheView), slotMappingContiguous,
                                              compressLensContiguous, compressSeqOffsetContiguous, seqLensContiguous,
                                              cacheModeOptional, uniqueExecutor.get());
    CHECK_RET(std::get<0>(scatterResult) != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

static aclnnStatus ProcessContiguous(const aclTensor* key, aclTensor* keyCacheRef, const aclTensor* slotMapping,
                                     const aclTensor* compressLensOptional, const aclTensor* compressSeqOffsetOptional,
                                     const aclTensor* seqLensOptional, char* cacheModeOptional, uint64_t* workspaceSize,
                                     aclOpExecutor** executor, UniqueExecutor& uniqueExecutor)
{
    auto keyContiguous = l0op::Contiguous(key, uniqueExecutor.get());
    CHECK_RET(keyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto keyCacheContiguous = const_cast<aclTensor*>(l0op::Contiguous(keyCacheRef, uniqueExecutor.get()));
    CHECK_RET(keyCacheContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto slotMappingContiguous = l0op::Contiguous(slotMapping, uniqueExecutor.get());
    CHECK_RET(slotMappingContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto compressLensContiguous = compressLensOptional;
    if (compressLensOptional != nullptr) {
        compressLensContiguous = l0op::Contiguous(compressLensOptional, uniqueExecutor.get());
        CHECK_RET(compressLensContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto compressSeqOffsetContiguous = compressSeqOffsetOptional;
    if (compressSeqOffsetOptional != nullptr) {
        compressSeqOffsetContiguous = l0op::Contiguous(compressSeqOffsetOptional, uniqueExecutor.get());
        CHECK_RET(compressSeqOffsetContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto seqLensContiguous = seqLensOptional;
    if (seqLensOptional != nullptr) {
        seqLensContiguous = l0op::Contiguous(seqLensOptional, uniqueExecutor.get());
        CHECK_RET(seqLensContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto scatterResult =
        l0op::ScatterPaCache(keyContiguous, keyCacheContiguous, slotMappingContiguous, compressLensContiguous,
                             compressSeqOffsetContiguous, seqLensContiguous, cacheModeOptional, uniqueExecutor.get());
    CHECK_RET(std::get<0>(scatterResult) != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto keyCacheViewCopy = l0op::ViewCopy(std::get<0>(scatterResult), keyCacheRef, uniqueExecutor.get());
    CHECK_RET(keyCacheViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnScatterPaCacheGetWorkspaceSize(const aclTensor* key, aclTensor* keyCacheRef,
                                                const aclTensor* slotMapping, const aclTensor* compressLensOptional,
                                                const aclTensor* compressSeqOffsetOptional,
                                                const aclTensor* seqLensOptional, char* cacheModeOptional,
                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnScatterPaCache,
                   DFX_IN(key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional,
                          seqLensOptional, cacheModeOptional),
                   DFX_OUT(keyCacheRef));

    const aclnnStatus nullPtrRet = CheckNullptr(key, keyCacheRef, slotMapping, workspaceSize, executor);
    if (nullPtrRet != ACLNN_SUCCESS) {
        return nullPtrRet;
    }

    CHECK_RET(CheckShape(key) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional,
                              seqLensOptional) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckCacheMode(cacheModeOptional) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    bool keyEmpty = key->GetViewShape().GetShapeSize() == 0 || keyCacheRef->GetViewShape().GetShapeSize() == 0;
    if (keyEmpty) {
        *workspaceSize = 0;
        auto uniqueExecutor = CREATE_EXECUTOR();
        CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Non-contiguous tensors are only supported in 3D key scenarios
    // (Scenario 1: when kernel tilingKey=700, it executes NormNonContiguous).
    bool isKey3Dim = (key->GetViewShape().GetDimNum() == KEY_DIM_NUM_NORMAL);
    if (isKey3Dim && IsSupportNonContiguous(key, keyCacheRef)) {
        return ProcessNonContiguous(key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional,
                                    seqLensOptional, cacheModeOptional, workspaceSize, executor, uniqueExecutor);
    }

    return ProcessContiguous(key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional,
                             seqLensOptional, cacheModeOptional, workspaceSize, executor, uniqueExecutor);
}

aclnnStatus aclnnScatterPaCache(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterPaCache);
    const auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER, "ScatterPaCache launch aicore failed.");
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
