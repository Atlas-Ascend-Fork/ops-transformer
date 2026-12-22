/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_indexer_quant_cache_v2.h"
#include "aclnn_indexer_quant_cache.h"
#include "indexer_quant_cache.h"
#include "../indexer_quant_cache_contract.h"

#include "aclnn_kernels/common/op_error_check.h"
#include <limits>
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "op_host/util/op_const_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr size_t CACHE_VIEW_DIM_NUM = 4;
constexpr size_t CACHE_BLOCKNUM_DIM = 0;
constexpr size_t CACHE_BLOCKSIZE_DIM = 1;
constexpr size_t CACHE_HEAD_DIM = 3;

// cacheRef/cacheScaleRef 的布局契约: 必须连续, 或仅 blockNum(维0)维非连续(分页)。
// [blockNum, blockSize, 1, headDim] 须满足:
//   - headDim 维 stride == 1(kernel 按行内连续字节散写);
//   - blockSize 维 stride == headDim(块内行紧密排布);
//   - blockNum 维 stride >= blockSize * headDim(块不重叠, == 时即完全连续)。
// 长度为 1 的轴其 stride 不参与寻址(索引恒为 0), 跳过校验:
bool CheckCacheLayout(const aclTensor* t, const char* name)
{
    const auto& viewShape = t->GetViewShape();
    if (viewShape.GetDimNum() != CACHE_VIEW_DIM_NUM) {
        return true;
    }
    const auto& strides = t->GetViewStrides();
    if (strides.size() != CACHE_VIEW_DIM_NUM) {
        return true; // 无 stride 信息, 按连续布局处理
    }
    const int64_t blockNum = viewShape.GetDim(CACHE_BLOCKNUM_DIM);
    const int64_t blockSize = viewShape.GetDim(CACHE_BLOCKSIZE_DIM);
    const int64_t headDim = viewShape.GetDim(CACHE_HEAD_DIM);
    const int64_t headStride = strides[CACHE_HEAD_DIM];
    const int64_t rowStride = strides[CACHE_BLOCKSIZE_DIM];
    const int64_t blockStride = strides[CACHE_BLOCKNUM_DIM];
    // dim2 固定为 1, 其 stride 不参与寻址, 不校验。
    if (headDim > 1 && headStride != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: stride of headDim(dim3) must be 1 (contiguous within a row), got %ld.",
                name, static_cast<long>(headStride));
        return false;
    }
    if (blockSize > 1 && rowStride != headDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: stride of blockSize(dim1) must equal headDim(%ld), got %ld. Only the blockNum(dim0) dimension "
                "may be non-contiguous.",
                name, static_cast<long>(headDim), static_cast<long>(rowStride));
        return false;
    }
    if (blockSize <= 0 || headDim <= 0 || blockSize > std::numeric_limits<int64_t>::max() / headDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: invalid blockSize or headDim.", name);
        return false;
    }
    if (blockNum > 1 && blockStride < blockSize * headDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: stride of blockNum(dim0) must be >= blockSize * headDim(%ld), got %ld. Blocks must not overlap.",
                name, static_cast<long>(blockSize * headDim), static_cast<long>(blockStride));
        return false;
    }
    return true;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnIndexerQuantCacheV2GetWorkspaceSize(aclTensor* cacheRef, aclTensor* cacheScaleRef, const aclTensor* x,
                                                     const aclTensor* slotMapping, int64_t quantMode, bool roundScale,
                                                     float xScale, int64_t scaleAlg, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    if (scaleAlg == 0) {
        return aclnnIndexerQuantCacheGetWorkspaceSize(cacheRef, cacheScaleRef, x, slotMapping, quantMode, roundScale,
                                                      xScale, workspaceSize, executor);
    }
    L2_DFX_PHASE_1(aclnnIndexerQuantCacheV2,
                   DFX_IN(cacheRef, cacheScaleRef, x, slotMapping, quantMode, roundScale, xScale, scaleAlg), DFX_OUT());

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    OP_CHECK_NULL(cacheRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cacheScaleRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(slotMapping, return ACLNN_ERR_PARAM_NULLPTR);

    if (!indexer_quant_cache::IsValidScaleAlg(quantMode, scaleAlg, cacheRef->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleAlg must be 0 or 1. Value 1 requires MXFP4 E2M1 or HiFloat4.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (quantMode == indexer_quant_cache::HIFP4_QUANT_MODE) {
        const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
        if ((arch != Ops::Base::DAV_9201 && arch != Ops::Base::DAV_9202) ||
            !indexer_quant_cache::IsValidQuantTypes(quantMode, cacheRef->GetDataType(), cacheScaleRef->GetDataType(),
                                                    x->GetDataType(), slotMapping->GetDataType())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "HiFloat4 requires a supported Ascend 960 device and matching tensor types.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (cacheRef->IsEmpty() || cacheScaleRef->IsEmpty() || x->IsEmpty() || slotMapping->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "aclnnIndexerQuantCacheV2 does not support empty tensor!");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto& cacheShape = cacheRef->GetViewShape();
    const auto& scaleShape = cacheScaleRef->GetViewShape();
    if (cacheShape.GetDimNum() != CACHE_VIEW_DIM_NUM || scaleShape.GetDimNum() != CACHE_VIEW_DIM_NUM ||
        cacheShape.GetDim(CACHE_BLOCKNUM_DIM) != scaleShape.GetDim(CACHE_BLOCKNUM_DIM) ||
        cacheShape.GetDim(CACHE_BLOCKSIZE_DIM) != scaleShape.GetDim(CACHE_BLOCKSIZE_DIM)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cacheRef and cacheScaleRef must be 4D with matching blockNum and blockSize.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // cacheRef/cacheScaleRef 布局契约校验: 连续或仅 blockNum 维非连续(分页), 其余布局直接报错。
    CHECK_RET(CheckCacheLayout(cacheRef, "cacheRef"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckCacheLayout(cacheScaleRef, "cacheScaleRef"), ACLNN_ERR_PARAM_INVALID);

    auto cacheView = uniqueExecutor->CreateView(cacheRef, cacheRef->GetViewShape(), cacheRef->GetStorageShape(),
                                                cacheRef->GetViewStrides(), cacheRef->GetViewOffset());
    CHECK_RET(cacheView != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto scaleView =
        uniqueExecutor->CreateView(cacheScaleRef, cacheScaleRef->GetViewShape(), cacheScaleRef->GetStorageShape(),
                                   cacheScaleRef->GetViewStrides(), cacheScaleRef->GetViewOffset());
    CHECK_RET(scaleView != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // x/slotMapping 的 kernel 按 view 逻辑 shape 连续寻址, 非连续输入先统一转连续(连续时零拷贝透传)
    const aclTensor* xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* slotMappingContiguous = l0op::Contiguous(slotMapping, uniqueExecutor.get());
    CHECK_RET(slotMappingContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto output =
        l0op::IndexerQuantCache(const_cast<aclTensor*>(cacheView), const_cast<aclTensor*>(scaleView), xContiguous,
                                slotMappingContiguous, quantMode, roundScale, xScale, scaleAlg, uniqueExecutor.get());
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnIndexerQuantCacheV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnIndexerQuantCacheV2);

    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
