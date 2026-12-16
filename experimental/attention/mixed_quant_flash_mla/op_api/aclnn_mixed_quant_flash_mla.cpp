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
 * \file aclnn_mixed_quant_flash_mla.cpp
 * \brief MixedQuantFlashMla公共aclnn接口：参数检查后调用编译框架生成的inner函数
 */

#include "aclnn_mixed_quant_flash_mla.h"
#include "opdev/common_types.h"
#include "../op_kernel/qfmla_a16c4_contract.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// inner 接口（由框架根据 L0 op 注册自动生成）
extern aclnnStatus aclnnInnerMixedQuantFlashMlaGetWorkspaceSize(
    const aclTensor* q, const aclTensor* kCache, const aclTensor* qDescale, const aclTensor* kDescale,
    const aclTensor* blockTable, const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
    const aclTensor* sequsedQOptional, const aclTensor* attnMaskOptional, const aclTensor* metadataOptional,
    const aclTensor* qRopeOptional, const aclTensor* kRopeOptional, int64_t quantMode, double softmaxScale,
    int64_t maskMode, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t headDimV, char* layoutQOptional,
    char* layoutKvOptional, char* layoutOutOptional, bool returnSoftmaxLse, const aclTensor* attnOutOut,
    const aclTensor* softmaxLseOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

extern aclnnStatus aclnnInnerMixedQuantFlashMla(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                const aclrtStream stream);

namespace {

aclnnStatus MixedQuantFlashMlaProcessSoftmaxLse(const aclTensor* q, bool returnSoftmaxLse, const aclTensor* softmaxLse,
                                                const aclTensor*& tempTensor, const aclTensor*& placeHolder)
{
    if (!returnSoftmaxLse) {
        std::vector<int64_t> shape = {0};
        tempTensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, shape.data(), 0, ACL_FORMAT_ND,
                                     shape.data(), shape.size(), nullptr);
        if (tempTensor == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Create placeholder tensor for softmaxLse failed.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        placeHolder = tempTensor;
    } else {
        if (softmaxLse == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                    "When returnSoftmaxLse is enabled, softmaxLse must be provided, but got nullptr.");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        const auto lseShape = softmaxLse->GetViewShape();
        const bool shapeOk = q != nullptr && q->GetViewShape().GetDimNum() == 3 && lseShape.GetDimNum() == 2 &&
                             lseShape.GetDim(0) == q->GetViewShape().GetDim(1) &&
                             lseShape.GetDim(1) == q->GetViewShape().GetDim(0);
        if (softmaxLse->GetDataType() != aclDataType::ACL_FLOAT || !shapeOk) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "softmaxLse must be FP32 with shape [Nq, T] when returnSoftmaxLse is enabled.");
            return ACLNN_ERR_PARAM_INVALID;
        }
        placeHolder = softmaxLse;
    }
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnMixedQuantFlashMlaGetWorkspaceSize(
    const aclTensor* q, const aclTensor* kCache, const aclTensor* qDescale, const aclTensor* kDescale,
    const aclTensor* blockTable, const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
    const aclTensor* sequsedQOptional, const aclTensor* attnMaskOptional, const aclTensor* metadataOptional,
    const aclTensor* qRopeOptional, const aclTensor* kRopeOptional, int64_t quantMode, double softmaxScale,
    int64_t maskMode, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t headDimV, const char* layoutQ,
    const char* layoutKv, const char* layoutOut, bool returnSoftmaxLse, const aclTensor* attnOut,
    const aclTensor* softmaxLseOptional, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("start aclnnMixedQuantFlashMlaGetWorkspaceSize");
    CHECK_COND(workspaceSize != nullptr && executor != nullptr, ACLNN_ERR_PARAM_NULLPTR,
               "workspaceSize and executor must be provided");
    CHECK_COND(maskMode == 0 || maskMode == 3, ACLNN_ERR_PARAM_INVALID,
               "A16C4 only supports mask_mode=0 (NO_MASK) or 3 (CAUSAL)");
    CHECK_COND(attnMaskOptional == nullptr, ACLNN_ERR_PARAM_INVALID, "A16C4 requires attn_mask=None");

    // 文档约束: metadata由mixed_quant_flash_mla_metadata生成，当前不支持不传入
    CHECK_COND(metadataOptional != nullptr, ACLNN_ERR_PARAM_INVALID,
               "metadata should be provided by mixed_quant_flash_mla_metadata, but got null");
    // 文档约束: layout_q/layout_kv/layout_out当前不支持不传入
    CHECK_COND(layoutQ != nullptr, ACLNN_ERR_PARAM_INVALID, "layoutQ should be provided, but got null");
    CHECK_COND(layoutKv != nullptr, ACLNN_ERR_PARAM_INVALID, "layoutKv should be provided, but got null");
    CHECK_COND(layoutOut != nullptr, ACLNN_ERR_PARAM_INVALID, "layoutOut should be provided, but got null");

    CHECK_COND(
        quantMode == qfmla_a16c4::kQuantMode && op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510,
        ACLNN_ERR_PARAM_INVALID, "MixedQuantFlashMla only supports A16C4 on arch35");
    // BF16 Q 不使用 descale；Q RoPE（若有）已拼入 q，K RoPE 单独传入。
    CHECK_COND(qDescale == nullptr || qDescale->GetViewShape().GetShapeSize() == 0, ACLNN_ERR_PARAM_INVALID,
               "A16C4 qDescale must be null or an empty tensor");
    CHECK_COND(kCache != nullptr, ACLNN_ERR_PARAM_INVALID, "A16C4 kCache must be provided");
    CHECK_COND(kCache->GetDataType() == ge::DT_FLOAT4_E2M1, ACLNN_ERR_PARAM_INVALID,
               "A16C4 kCache must have dtype ACL_FLOAT4_E2M1");
    CHECK_COND(IsContiguous(kCache), ACLNN_ERR_PARAM_INVALID, "A16C4 packed KV cache must be contiguous");
    CHECK_COND(qRopeOptional == nullptr, ACLNN_ERR_PARAM_INVALID,
               "A16C4 requires qRope to be null; Q RoPE is stored in the last 64 dimensions of D576 q");
    // 必传或省略取决于 Q 的维度（D576/D512），由 Host 校验；此处只检查非空输入的连续性。
    CHECK_COND(kRopeOptional == nullptr || IsContiguous(kRopeOptional), ACLNN_ERR_PARAM_INVALID,
               "A16C4 kRope must be contiguous when provided");

    const aclTensor* placeHolder = nullptr;
    const aclTensor* tempTensor = nullptr;

    aclnnStatus ret =
        MixedQuantFlashMlaProcessSoftmaxLse(q, returnSoftmaxLse, softmaxLseOptional, tempTensor, placeHolder);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    ret = aclnnInnerMixedQuantFlashMlaGetWorkspaceSize(
        q, kCache, qDescale, kDescale, blockTable, cacheSeqlens, cuSeqlensQOptional, sequsedQOptional, attnMaskOptional,
        metadataOptional, qRopeOptional, kRopeOptional, quantMode, softmaxScale, maskMode, maxSeqlenQ, maxSeqlenKv,
        headDimV, const_cast<char*>(layoutQ), const_cast<char*>(layoutKv), const_cast<char*>(layoutOut),
        returnSoftmaxLse, attnOut, placeHolder, workspaceSize, executor);

    if (!returnSoftmaxLse) {
        aclDestroyTensor(tempTensor);
    }

    return ret;
}

aclnnStatus aclnnMixedQuantFlashMla(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream)
{
    return aclnnInnerMixedQuantFlashMla(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
