/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mixed_quant_flash_mla_metadata.h"
#include "acl/acl_rt.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include <cstring>
#include <string>
#include <unordered_set>
#include "../../../mixed_quant_flash_mla/op_kernel/qfmla_a16c4_contract.h"

namespace {
class MixedQuantFlashMlaMetadataCheck {
public:
    static inline aclnnStatus ParamsCheck(const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
                                          const aclTensor* sequsedQOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                          int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                          int64_t quantMode, int64_t maskMode, const char* layoutQ,
                                          const aclTensor* metadata);

private:
    static inline bool IsTensorExist(const aclTensor* tensor);

    static inline aclnnStatus CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens);

    static inline aclnnStatus CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                            int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV, int64_t quantMode,
                                            const char* layoutQ);
    static inline aclnnStatus CheckMask(int64_t maskMode);
    static inline aclnnStatus CheckExistency(const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
                                             const aclTensor* metadata);
    static inline aclnnStatus CheckConsistency(const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
                                               const aclTensor* sequsedQOptional);
};

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::ParamsCheck(
    const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional,
    int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
    int64_t quantMode, int64_t maskMode, const char* layoutQ, const aclTensor* metadata)
{
    auto ret = CheckBaseAttr(maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDimQk, headDimV, quantMode, layoutQ);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckMask(maskMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckExistency(cacheSeqlens, cuSeqlensQOptional, metadata);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckConsistency(cacheSeqlens, cuSeqlensQOptional, sequsedQOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

inline bool MixedQuantFlashMlaMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return (tensor != nullptr) && (tensor->GetViewShape().GetDimNum() > 0) && (tensor->GetViewShape().GetDim(0) > 0) &&
           (tensor->GetData() != nullptr);
}

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                                                  int64_t numHeadsQ, int64_t numHeadsKv,
                                                                  int64_t headDimQk, int64_t headDimV,
                                                                  int64_t quantMode, const char* layoutQ)
{
    CHECK_COND(
        quantMode == qfmla_a16c4::kQuantMode && op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510,
        ACLNN_ERR_RUNTIME_ERROR, "MixedQuantFlashMlaMetadata only supports A16C4 on arch35");
    CHECK_COND(maxSeqlenQ >= 1 && maxSeqlenQ <= qfmla_a16c4::kMaxQueryLen && maxSeqlenKv >= 1, ACLNN_ERR_RUNTIME_ERROR,
               "A16C4 metadata requires explicit positive Q/KV upper bounds");
    static const std::unordered_set<int64_t> numHeadsQSet = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    CHECK_COND(numHeadsQSet.count(numHeadsQ) > 0, ACLNN_ERR_RUNTIME_ERROR,
               "numHeadsQ must be one of {1,2,4,6,8,12,16,24,32,48,64,96,128}, but got %ld", numHeadsQ);
    CHECK_COND(headDimQk == qfmla_a16c4::kNopeDim || headDimQk == qfmla_a16c4::kQkDim, ACLNN_ERR_RUNTIME_ERROR,
               "headDimQk must be 512 or 576");
    CHECK_COND(layoutQ != nullptr && std::string(layoutQ) == "TND", ACLNN_ERR_RUNTIME_ERROR, "layoutQ must be TND");
    CHECK_COND(numHeadsKv == 1, ACLNN_ERR_RUNTIME_ERROR, "numHeadsKv must be 1");
    CHECK_COND(headDimV == qfmla_a16c4::kValueDim, ACLNN_ERR_RUNTIME_ERROR, "headDimV must be 512");
    return ACLNN_SUCCESS;
}

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::CheckMask(int64_t maskMode)
{
    CHECK_COND(maskMode == 0 || maskMode == 3, ACLNN_ERR_RUNTIME_ERROR,
               "A16C4 only supports mask_mode=0 (NO_MASK) or 3 (CAUSAL)");
    return ACLNN_SUCCESS;
}

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::CheckExistency(const aclTensor* cacheSeqlens,
                                                                   const aclTensor* cuSeqlensQOptional,
                                                                   const aclTensor* metadata)
{
    CHECK_COND(metadata != nullptr, ACLNN_ERR_RUNTIME_ERROR, "metadata should be provided, but got null");
    CHECK_COND(op::IsContiguous(metadata) && metadata->GetStorageFormat() == ge::FORMAT_ND, ACLNN_ERR_RUNTIME_ERROR,
               "metadata must be contiguous ND");
    CHECK_COND(metadata->GetDataType() == ge::DT_INT32, ACLNN_ERR_RUNTIME_ERROR,
               "metadata only supports int32, but got %s", op::ToString(metadata->GetDataType()).GetString());
    CHECK_COND(metadata->GetViewShape().GetDimNum() == 2 && metadata->GetViewShape().GetDim(0) == 2 &&
                   metadata->GetViewShape().GetDim(1) > 0,
               ACLNN_ERR_RUNTIME_ERROR, "metadata shape must be (2, maxScheduleSize), but got dimNum=%ld",
               metadata->GetViewShape().GetDimNum());

    // 文档约束: cache_seqlens为必选输入
    CHECK_COND(IsTensorExist(cacheSeqlens), ACLNN_ERR_RUNTIME_ERROR,
               "cacheSeqlens must be provided in MLA scenario, but got null");

    CHECK_COND(IsTensorExist(cuSeqlensQOptional), ACLNN_ERR_RUNTIME_ERROR,
               "cuSeqlensQOptional must be provided for TND");
    return ACLNN_SUCCESS;
}

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::CheckConsistency(const aclTensor* cacheSeqlens,
                                                                     const aclTensor* cuSeqlensQOptional,
                                                                     const aclTensor* sequsedQOptional)
{
    CHECK_COND(cacheSeqlens->GetDataType() == ge::DT_INT32 && cuSeqlensQOptional->GetDataType() == ge::DT_INT32 &&
                   (sequsedQOptional == nullptr || sequsedQOptional->GetDataType() == ge::DT_INT32),
               ACLNN_ERR_RUNTIME_ERROR, "Q/KV sequence tensors must be int32");

    // cache_seqlens为必选输入, batchSize直接取其shape首个维度
    CHECK_COND(IsTensorExist(cacheSeqlens), ACLNN_ERR_RUNTIME_ERROR, "cacheSeqlens must be provided and non-empty");
    CHECK_COND(cacheSeqlens->GetViewShape().GetDimNum() == 1, ACLNN_ERR_RUNTIME_ERROR,
               "cacheSeqlens must be 1D tensor, but got %ld dims", cacheSeqlens->GetViewShape().GetDimNum());
    int64_t batchSize = cacheSeqlens->GetViewShape().GetDim(0);
    CHECK_COND(batchSize > 0, ACLNN_ERR_RUNTIME_ERROR,
               "cacheSeqlens shape must be (batchSize,) with batchSize > 0, but got %ld", batchSize);

    bool isCu = true;
    CHECK_COND(CheckSeqLens(isCu, batchSize, cuSeqlensQOptional) == ACLNN_SUCCESS, ACLNN_ERR_RUNTIME_ERROR,
               "cuSeqlensQOptional is not valid!");
    CHECK_COND(CheckSeqLens(!isCu, batchSize, sequsedQOptional) == ACLNN_SUCCESS, ACLNN_ERR_RUNTIME_ERROR,
               "sequsedQOptional is not valid!");

    return ACLNN_SUCCESS;
}

inline aclnnStatus MixedQuantFlashMlaMetadataCheck::CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }

    CHECK_COND(seqLens->GetViewShape().GetDimNum() == 1, ACLNN_ERR_RUNTIME_ERROR,
               "seqLens must be 1D tensor, but got %ld dims", seqLens->GetViewShape().GetDimNum());

    if (isCu) {
        CHECK_COND(seqLens->GetViewShape().GetDim(0) == batchSize + 1, ACLNN_ERR_RUNTIME_ERROR,
                   "cuSeqLens shape must be (batchSize+1,), but got %ld", seqLens->GetViewShape().GetDim(0));
    } else {
        CHECK_COND(seqLens->GetViewShape().GetDim(0) == batchSize, ACLNN_ERR_RUNTIME_ERROR,
                   "seqLens shape must be (batchSize,), but got %ld", seqLens->GetViewShape().GetDim(0));
    }

    return ACLNN_SUCCESS;
}
} // namespace

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(MixedQuantFlashMlaMetadata);

const aclTensor* MixedQuantFlashMlaMetadata(const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
                                            const aclTensor* sequsedQOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                            int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                            int64_t quantMode, int64_t maskMode, const char* layoutQ,
                                            const char* socVersion, int64_t aicCoreNum, int64_t aivCoreNum,
                                            int64_t metadataDimNum, int64_t metadataRowSize, const aclTensor* metaData,
                                            aclOpExecutor* executor)
{
    L0_DFX(MixedQuantFlashMlaMetadata, cacheSeqlens, cuSeqlensQOptional, sequsedQOptional, maxSeqlenQ, maxSeqlenKv,
           numHeadsQ, numHeadsKv, headDimQk, headDimV, quantMode, maskMode, layoutQ, socVersion, aicCoreNum, aivCoreNum,
           metadataDimNum, metadataRowSize, metaData);

    static internal::AicpuTaskSpace space("MixedQuantFlashMlaMetadata");

    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        MixedQuantFlashMlaMetadata,
        OP_ATTR_NAMES({"max_seqlen_q", "max_seqlen_kv", "num_heads_q", "num_heads_kv", "head_dim_qk", "head_dim_v",
                       "quant_mode", "mask_mode", "layout_q", "soc_version", "aic_core_num", "aiv_core_num",
                       "metadata_dim_num", "metadata_row_size"}),
        OP_INPUT(cacheSeqlens, cuSeqlensQOptional, sequsedQOptional), OP_OUTPUT(metaData),
        OP_ATTR(maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDimQk, headDimV, quantMode, maskMode, layoutQ,
                socVersion, aicCoreNum, aivCoreNum, metadataDimNum, metadataRowSize));
    OP_CHECK(ret == ACL_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MixedQuantFlashMlaMetadata"
                                              " ADD_TO_LAUNCHER_LIST_AICPU failed."),
             return nullptr);
    return metaData;
}

} // namespace l0op

extern "C" {

aclnnStatus aclnnMixedQuantFlashMlaMetadataGetWorkspaceSize(
    const aclTensor* cacheSeqlens, int64_t numHeadsQ, int64_t numHeadsKv, int64_t quantMode,
    const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
    int64_t headDimQk, int64_t headDimV, int64_t maskMode, const char* layoutQ, const aclTensor* metaData,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_COND(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR,
               "workspaceSize and executor must be provided");
    L2_DFX_PHASE_1(aclnnMixedQuantFlashMlaMetadata,
                   DFX_IN(cacheSeqlens, numHeadsQ, numHeadsKv, quantMode, cuSeqlensQOptional, sequsedQOptional,
                          maxSeqlenQ, maxSeqlenKv, headDimQk, headDimV, maskMode, layoutQ),
                   DFX_OUT(metaData));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Torch/schema 层已经对可选属性应用默认值。这里不能把 0/负数静默改成合法值，
    // 否则异常 case 会绕过 checker。仅为空 layout 按当前唯一支持布局 TND 应用默认值。
    layoutQ = (layoutQ != nullptr && strlen(layoutQ) > 0) ? layoutQ : "TND";

    // Page size is fixed at 128 tokens; the scheduler is independent of KV axis order.

    auto ret = MixedQuantFlashMlaMetadataCheck::ParamsCheck(cacheSeqlens, cuSeqlensQOptional, sequsedQOptional,
                                                            maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDimQk,
                                                            headDimV, quantMode, maskMode, layoutQ, metaData);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    const aclTensor* cacheSeqlensContiguous = nullptr;
    if (cacheSeqlens != nullptr) {
        cacheSeqlensContiguous = l0op::Contiguous(cacheSeqlens, uniqueExecutor.get());
        if (cacheSeqlensContiguous == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "cacheSeqlens contiguous is null");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const aclTensor* cuSeqlensQOptionalContiguous = nullptr;
    if (cuSeqlensQOptional != nullptr) {
        cuSeqlensQOptionalContiguous = l0op::Contiguous(cuSeqlensQOptional, uniqueExecutor.get());
        if (cuSeqlensQOptionalContiguous == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "cuSeqlensQOptional contiguous is null");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    const aclTensor* sequsedQOptionalContiguous = nullptr;
    if (sequsedQOptional != nullptr) {
        sequsedQOptionalContiguous = l0op::Contiguous(sequsedQOptional, uniqueExecutor.get());
        if (sequsedQOptionalContiguous == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "sequsedQOptional contiguous is null");
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }
    // 与主算子 ACLNN tiling 保持一致：优先获取当前线程的有效核数（含 stream 控核）。
    // 查询失败时，与 opbase InitL2Phase1Context 一样回退到硬件平台核数。
    const op::PlatformInfo& npuInfo = op::GetCurrentPlatformInfo();
    uint32_t aicCoreNum = 0;
    uint32_t aivCoreNum = 0;
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &aicCoreNum) != ACL_SUCCESS) {
        aicCoreNum = npuInfo.GetCubeCoreNum();
    }
    if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &aivCoreNum) != ACL_SUCCESS) {
        aivCoreNum = npuInfo.GetVectorCoreNum();
    }
    const char* socVersion = npuInfo.GetSocLongVersion().c_str();

    constexpr int64_t DIM_ONE = 1;
    constexpr int64_t DIM_TWO = 2;
    constexpr int64_t DIM_IDX_0 = 0;
    constexpr int64_t DIM_IDX_1 = 1;
    const int64_t metadataDimNum = metaData->GetViewShape().GetDimNum();
    int64_t metadataRowSize = 0;
    if (metadataDimNum >= DIM_TWO) {
        metadataRowSize = metaData->GetViewShape().GetDim(DIM_IDX_1);
    } else if (metadataDimNum == DIM_ONE) {
        metadataRowSize = metaData->GetViewShape().GetDim(DIM_IDX_0);
    }

    auto output = l0op::MixedQuantFlashMlaMetadata(
        cacheSeqlensContiguous, cuSeqlensQOptionalContiguous, sequsedQOptionalContiguous, maxSeqlenQ, maxSeqlenKv,
        numHeadsQ, numHeadsKv, headDimQk, headDimV, quantMode, maskMode, layoutQ, socVersion, aicCoreNum, aivCoreNum,
        metadataDimNum, metadataRowSize, metaData, uniqueExecutor.get());
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

__attribute__((visibility("default"))) aclnnStatus aclnnMixedQuantFlashMlaMetadata(void* workspace,
                                                                                   uint64_t workspaceSize,
                                                                                   aclOpExecutor* executor,
                                                                                   aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMixedQuantFlashMlaMetadata);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
