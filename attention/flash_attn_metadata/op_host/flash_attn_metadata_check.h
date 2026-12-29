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
 * \file flash_attn_metadata_check.h
 * \brief
 */

#include <algorithm>
#include <vector>
#include <utility>
#include <unordered_set>
#include <string>
#include "log/log.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/data_type_utils.h"
#include "opdev/tensor_view_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

class FlashAttnMetadataCheck {
public:
    static inline aclnnStatus ParamsCheck(const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
                                          const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional,
                                          int64_t& batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                          int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                          int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ,
                                          const char* layoutKv, const char* layoutOut, const aclTensor* metadata,
                                          bool isGradEnabled);

private:
    static constexpr int64_t NONE_VALUE = -1;
    static constexpr const char* FLASH_ATTN_METADATA_OP_NAME = "aclnnFlashAttnMetadata";

    static inline bool IsTensorExist(const aclTensor* tensor);
    static inline bool IsPA(const char* layout);
    static inline aclnnStatus CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens);

    static inline aclnnStatus CheckBaseAttr(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                            int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                            const char* layoutQ, const char* layoutKv, const char* layoutOut,
                                            bool isGradEnabled);

    static inline aclnnStatus CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight);

    static inline aclnnStatus CheckExistency(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                             const char* layoutQ, const char* layoutKv,
                                             const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
                                             const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional,
                                             const aclTensor* metadata);

    static inline aclnnStatus CheckConsistency(int64_t& batchSize, int64_t numHeadsQ, int64_t numHeadsKv,
                                               const aclTensor* cuSeqlensQOptional,
                                               const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
                                               const aclTensor* sequsedKvOptional);
};

inline aclnnStatus FlashAttnMetadataCheck::ParamsCheck(
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, int64_t& batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
    int64_t numHeadsKv, int64_t headDim, int64_t headDimV, int64_t maskMode, int64_t winLeft, int64_t winRight,
    const char* layoutQ, const char* layoutKv, const char* layoutOut, const aclTensor* metadata, bool isGradEnabled)
{
    auto ret = CheckBaseAttr(batchSize, maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDim, headDimV, layoutQ,
                             layoutKv, layoutOut, isGradEnabled);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (isGradEnabled) {
        if (maxSeqlenQ < 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
                                                  "maxSeqlenQ must be greater than or equal to 0 when isGradEnabled "
                                                  "is true");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (maxSeqlenKv < 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenKv",
                                                  std::to_string(maxSeqlenKv),
                                                  "maxSeqlenKv must be greater than or equal to 0 when isGradEnabled "
                                                  "is true");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    ret = CheckMask(maskMode, winLeft, winRight);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckExistency(batchSize, maxSeqlenQ, maxSeqlenKv, layoutQ, layoutKv, cuSeqlensQOptional, cuSeqlensKvOptional,
                         sequsedQOptional, sequsedKvOptional, metadata);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckConsistency(batchSize, numHeadsQ, numHeadsKv, cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional,
                           sequsedKvOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

inline bool FlashAttnMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return tensor != nullptr;
}

inline bool FlashAttnMetadataCheck::IsPA(const char* layout)
{
    return (strcmp(layout, "PA_BNBD") == 0 || strcmp(layout, "PA_BBND") == 0 || strcmp(layout, "PA_NZ") == 0);
}

inline aclnnStatus FlashAttnMetadataCheck::CheckBaseAttr(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                                         int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim,
                                                         int64_t headDimV, const char* layoutQ, const char* layoutKv,
                                                         const char* layoutOut, bool isGradEnabled)
{
    int64_t MIN_BATCH = 0;
    int64_t MAX_BATCH = 65536;
    if (batchSize != NONE_VALUE && (batchSize <= MIN_BATCH || batchSize >= MAX_BATCH)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "batchSize", std::to_string(batchSize),
                                              "batchSize must be " + std::to_string(NONE_VALUE) + " or between (" +
                                                  std::to_string(MIN_BATCH) + ", " + std::to_string(MAX_BATCH) + ")");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maxSeqlenQ != NONE_VALUE && maxSeqlenQ < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
            "maxSeqlenQ must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maxSeqlenKv != NONE_VALUE && maxSeqlenKv < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenKv", std::to_string(maxSeqlenKv),
            "maxSeqlenKv must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (numHeadsQ <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ", std::to_string(numHeadsQ),
                                              "numHeadsQ must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numHeadsKv <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "numHeadsKv", std::to_string(numHeadsKv),
                                              "numHeadsKv must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (isGradEnabled) {
        // FAG：is_grad_enabled=true 服务 flash_attn_grad。D/Dv ∈ (0, 768]，
        // 必须 D==Dv，唯一例外 D=192 且 Dv=128。
        constexpr int64_t HEAD_DIM_MIN = 0;
        constexpr int64_t HEAD_DIM_MAX = 768;
        const int64_t effectiveHeadDimV = (headDimV == NONE_VALUE) ? headDim : headDimV;
        if (headDim <= HEAD_DIM_MIN || headDim > HEAD_DIM_MAX) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "headDim", std::to_string(headDim),
                                                  "headDim must be in (" + std::to_string(HEAD_DIM_MIN) + ", " +
                                                      std::to_string(HEAD_DIM_MAX) + "] when isGradEnabled is true");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (effectiveHeadDimV <= HEAD_DIM_MIN || effectiveHeadDimV > HEAD_DIM_MAX) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "headDimV",
                                                  std::to_string(effectiveHeadDimV),
                                                  "headDimV must be in (" + std::to_string(HEAD_DIM_MIN) + ", " +
                                                      std::to_string(HEAD_DIM_MAX) + "] when isGradEnabled is true");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const bool allowMismatch = (headDim == 192 && effectiveHeadDimV == 128);
        if (headDim != effectiveHeadDimV && !allowMismatch) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "headDim and headDimV",
                std::to_string(headDim) + ", " + std::to_string(headDimV),
                "headDim must equal headDimV when isGradEnabled is true; only D=192,Dv=128 is allowed");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        // headDimV 为 NONE_VALUE(-1) 时表示 V 的 head_dim 等于 headDim (QK 维)
        const int64_t effectiveHeadDimV = (headDimV == NONE_VALUE) ? headDim : headDimV;
        // 支持的 (head_dim, head_dim_v) 组合, 与 flash_attn 主算子 checker 保持一致
        static const std::vector<std::pair<int64_t, int64_t>> supportedDimCombos = {
            {64, 64}, {72, 72}, {128, 128}, {256, 256}, {192, 128}};
        if (std::find(supportedDimCombos.begin(), supportedDimCombos.end(),
                      std::make_pair(headDim, effectiveHeadDimV)) == supportedDimCombos.end()) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "headDim and headDimV",
                std::to_string(headDim) + ", " + std::to_string(headDimV),
                "The (head_dim, head_dim_v) combination is not supported, supported: (64,64), (72,72), (128,128), "
                "(256,256), (192,128)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    static const std::unordered_set<std::string> layoutQSet = {"BSND", "TND", "BNSD"};
    if (layoutQSet.count(layoutQ) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
                                              "layoutQ only supports BSND, TND, BNSD");
        return ACLNN_ERR_PARAM_INVALID;
    }

    static const std::unordered_set<std::string> layoutKvSet = {"BSND", "TND", "BNSD", "PA_BNBD", "PA_BBND", "PA_NZ"};
    if (layoutKvSet.count(layoutKv) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "layoutKv", layoutKv,
                                              "layoutKv only supports BSND, TND, BNSD, PA_BNBD, PA_BBND, PA_NZ");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // PA_NZ 的 D 轴分形粒度为 16 元素, head_dim 非 16 倍数时主算子 kernel 内 d1 = headDim/16 截断会静默算错
    if (strcmp(layoutKv, "PA_NZ") == 0 && headDim % 16 != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            FLASH_ATTN_METADATA_OP_NAME, "headDim", std::to_string(headDim),
            "When layout_kv is PA_NZ, headDim must be 16-aligned (D axis fractal of NZ is 16 elements)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    static const std::unordered_set<std::string> layoutOutSet = {"BSND", "TND", "BNSD"};
    if (layoutOutSet.count(layoutOut) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "layoutOut", layoutOut,
                                              "layoutOut only supports BSND, TND, BNSD");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashAttnMetadataCheck::CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight)
{
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;
    constexpr int64_t WINDOW_MASK = 4;

    static const std::unordered_set<int64_t> maskSet = {NO_MASK, CAUSAL_MASK, WINDOW_MASK};
    if (maskSet.count(maskMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "maskMode", std::to_string(maskMode),
                                              "maskMode only supports 0, 3, 4");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (maskMode == NO_MASK || maskMode == CAUSAL_MASK) {
        if (winLeft != NONE_VALUE) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "winLeft", std::to_string(winLeft),
                "When maskMode is " + std::to_string(maskMode) + ", winLeft must be " + std::to_string(NONE_VALUE));
            return ACLNN_ERR_PARAM_INVALID;
        }

        if (winRight != NONE_VALUE) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "winRight", std::to_string(winRight),
                "When maskMode is " + std::to_string(maskMode) + ", winRight must be " + std::to_string(NONE_VALUE));
            return ACLNN_ERR_PARAM_INVALID;
        }

    } else if (maskMode == WINDOW_MASK) {
        if (winLeft < NONE_VALUE) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "winLeft", std::to_string(winLeft),
                                                  "When maskMode is " + std::to_string(maskMode) +
                                                      ", winLeft must be " + std::to_string(NONE_VALUE) +
                                                      " or greater than or equal to 0");
            return ACLNN_ERR_PARAM_INVALID;
        }

        if (winRight < NONE_VALUE) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "winRight", std::to_string(winRight),
                                                  "When maskMode is " + std::to_string(maskMode) +
                                                      ", winRight must be " + std::to_string(NONE_VALUE) +
                                                      " or greater than or equal to 0");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashAttnMetadataCheck::CheckExistency(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                                          const char* layoutQ, const char* layoutKv,
                                                          const aclTensor* cuSeqlensQOptional,
                                                          const aclTensor* cuSeqlensKvOptional,
                                                          const aclTensor* sequsedQOptional,
                                                          const aclTensor* sequsedKvOptional, const aclTensor* metadata)
{
    if (metadata == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                                 "metadata should be provided, but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (metadata->GetDataType() != aclDataType::ACL_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                              op::ToString(metadata->GetDataType()).GetString(),
                                              "metadata dtype must be INT32");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (strcmp(layoutQ, "TND") == 0) {
        // layoutQ为TND时，必须传入cuSeqlensQOptional
        if (!IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is TND, cuSeqlensQOptional should be provided, "
                                                     "but got null");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        // layoutQ不为TND时，不可以传入cuSeqlensQOptional
        if (IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is not TND, cuSeqlensQOptional should not be "
                                                     "provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }

        // maxSeqlenQ和sequsedQOptional必须有一个
        if (maxSeqlenQ <= 0 && !IsTensorExist(sequsedQOptional)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
                "When layoutQ is not TND, at least one of maxSeqlenQ or sequsedQOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }

        // batchSize和sequsedQOptional必须有一个
        if (batchSize <= 0 && !IsTensorExist(sequsedQOptional)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "batchSize", std::to_string(batchSize),
                "When layoutQ is not TND, at least one of batchSize or sequsedQOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (strcmp(layoutKv, "TND") == 0) {
        // layoutQ为TND时，必须传入cuSeqlensKvOptional
        if (!IsTensorExist(cuSeqlensKvOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensKvOptional",
                                                     "When layoutKv is TND, cuSeqlensKvOptional should be provided, "
                                                     "but got null");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (IsPA(layoutKv)) {
        if (!IsTensorExist(sequsedKvOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "sequsedKvOptional",
                                                     "When layoutKv is PA, sequsedKvOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        // layoutKv不为TND时，不可以传入cuSeqlensKvOptional
        if (IsTensorExist(cuSeqlensKvOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensKvOptional",
                                                     "When layoutKv is not TND, cuSeqlensKvOptional should not be "
                                                     "provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }
        // maxSeqlenKv和sequsedKvOptional必须有一个
        if (maxSeqlenKv <= 0 && !IsTensorExist(sequsedKvOptional)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenKv", std::to_string(maxSeqlenKv),
                "When layoutKv is not TND, at least one of maxSeqlenKv or sequsedKvOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashAttnMetadataCheck::CheckConsistency(int64_t& batchSize, int64_t numHeadsQ, int64_t numHeadsKv,
                                                            const aclTensor* cuSeqlensQOptional,
                                                            const aclTensor* cuSeqlensKvOptional,
                                                            const aclTensor* sequsedQOptional,
                                                            const aclTensor* sequsedKvOptional)
{
    bool isCu = true;
    if (batchSize <= 0) {
        if (CheckSeqLens(isCu, 0, cuSeqlensQOptional) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (CheckSeqLens(isCu, 0, cuSeqlensKvOptional) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (CheckSeqLens(!isCu, 0, sequsedQOptional) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (CheckSeqLens(!isCu, 0, sequsedKvOptional) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }

        if (sequsedQOptional != nullptr) {
            batchSize = sequsedQOptional->GetViewShape().GetDim(0);
        } else if (cuSeqlensQOptional != nullptr) {
            batchSize = cuSeqlensQOptional->GetViewShape().GetDim(0) - 1;
        }
        constexpr int64_t MAX_BATCH = 65536;
        if (batchSize <= 0 || batchSize >= MAX_BATCH) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                FLASH_ATTN_METADATA_OP_NAME, "batchSize", std::to_string(batchSize),
                "Derived batchSize must be between (0, " + std::to_string(MAX_BATCH) + ")");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (CheckSeqLens(isCu, batchSize, cuSeqlensQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(isCu, batchSize, cuSeqlensKvOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(!isCu, batchSize, sequsedQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(!isCu, batchSize, sequsedKvOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (numHeadsQ % numHeadsKv != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ and numHeadsKv",
                                               std::to_string(numHeadsQ) + ", " + std::to_string(numHeadsKv),
                                               "numHeadsQ must be divisible by numHeadsKv");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashAttnMetadataCheck::CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }

    if (seqLens->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(FLASH_ATTN_METADATA_OP_NAME, "seqLens",
                                     std::to_string(seqLens->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (seqLens->GetDataType() != aclDataType::ACL_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "seqLens",
                                              op::ToString(seqLens->GetDataType()).GetString(),
                                              "seqLens dtype must be INT32");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (seqLens->GetViewShape().GetDim(0) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "seqLens",
                                                  std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                  "seqLens must not be an empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (batchSize <= 0) {
        return ACLNN_SUCCESS;
    }

    if (isCu) {
        if (seqLens->GetViewShape().GetDim(0) != batchSize + 1) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "seqLens",
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      "cuSeqLens shape must be (batchSize+1,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (seqLens->GetViewShape().GetDim(0) != batchSize) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_ATTN_METADATA_OP_NAME, "seqLens",
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      "seqLens shape must be (batchSize,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
