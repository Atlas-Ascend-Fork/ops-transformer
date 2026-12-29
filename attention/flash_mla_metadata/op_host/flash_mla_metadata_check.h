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
 * \file flash_mla_metadata_check.h
 * \brief MLA metadata checker.
 * MLA uses M96/S2=112 on arch35 and M64/S2=128 on arch92.
 * GenMetadata emits the architecture tile from flash_mla/op_kernel/utils/flash_mla_config.h;
 * the main kernel checks the same dimensions in its Cube InitBuffers().
 */

#ifndef FLASH_MLA_METADATA_CHECK_H
#define FLASH_MLA_METADATA_CHECK_H

#include <unordered_set>
#include <string>
#include "../../flash_mla/op_kernel/flash_mla_shared.h"
#include "log/log.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/data_type_utils.h"
#include "opdev/tensor_view_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

class FlashMlaMetadataCheck {
public:
    static inline aclnnStatus ParamsCheck(const aclTensor* cuSeqlensQOptional, const aclTensor* cacheSeqlensOptional,
                                          const aclTensor* sequsedQOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                          int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                          int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ,
                                          const aclTensor* metadata, uint32_t aicCoreNum, uint32_t aivCoreNum);

private:
    static constexpr int64_t NONE_VALUE = -1;
    static constexpr const char* FLASH_MLA_OP_NAME = "aclnnFlashMlaMetadata";

    static inline bool IsTensorExist(const aclTensor* tensor);
    static inline aclnnStatus CheckSeqLens(const char* name, bool isCu, int64_t batchSize, const aclTensor* seqLens);

    static inline aclnnStatus CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                            int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                            const char* layoutQ);

    static inline aclnnStatus CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight);

    static inline aclnnStatus CheckExistency(int64_t maxSeqlenQ, const char* layoutQ,
                                             const aclTensor* cuSeqlensQOptional, const aclTensor* cacheSeqlensOptional,
                                             const aclTensor* sequsedQOptional, const aclTensor* metadata,
                                             int64_t& batchSize);

    static inline aclnnStatus CheckConsistency(int64_t batchSize, const aclTensor* cuSeqlensQOptional,
                                               const aclTensor* cacheSeqlensOptional,
                                               const aclTensor* sequsedQOptional);

    static inline aclnnStatus CheckMetadataCapacity(const aclTensor* metadata, int64_t batchSize, uint32_t aicCoreNum,
                                                    uint32_t aivCoreNum);
};

inline aclnnStatus FlashMlaMetadataCheck::ParamsCheck(
    const aclTensor* cuSeqlensQOptional, const aclTensor* cacheSeqlensOptional, const aclTensor* sequsedQOptional,
    int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
    int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ, const aclTensor* metadata,
    uint32_t aicCoreNum, uint32_t aivCoreNum)
{
    if (aicCoreNum <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "aicCoreNum", std::to_string(aicCoreNum),
                                              "The value of aicCoreNum must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (aivCoreNum <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "aivCoreNum", std::to_string(aivCoreNum),
                                              "The value of aivCoreNum must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto ret = CheckBaseAttr(maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDimQk, headDimV, layoutQ);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckMask(maskMode, winLeft, winRight);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    int64_t batchSize = NONE_VALUE;
    ret = CheckExistency(maxSeqlenQ, layoutQ, cuSeqlensQOptional, cacheSeqlensOptional, sequsedQOptional, metadata,
                         batchSize);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckMetadataCapacity(metadata, batchSize, aicCoreNum, aivCoreNum);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckConsistency(batchSize, cuSeqlensQOptional, cacheSeqlensOptional, sequsedQOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                                        int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                                        const char* layoutQ)
{
    if (layoutQ == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_MLA_OP_NAME, "layoutQ", "layoutQ must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (maxSeqlenQ != NONE_VALUE && maxSeqlenQ < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            FLASH_MLA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
            "maxSeqlenQ must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maxSeqlenKv != NONE_VALUE && maxSeqlenKv < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            FLASH_MLA_OP_NAME, "maxSeqlenKv", std::to_string(maxSeqlenKv),
            "maxSeqlenKv must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numHeadsQ < FlashMlaCommon::MLA_QUERY_HEADS_LOWER_BOUND ||
        numHeadsQ > FlashMlaCommon::MLA_QUERY_HEADS_UPPER_BOUND) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "numHeadsQ", std::to_string(numHeadsQ),
                                              "The current value is not within the valid range. "
                                              "The valid range is [" +
                                                  std::to_string(FlashMlaCommon::MLA_QUERY_HEADS_LOWER_BOUND) + ", " +
                                                  std::to_string(FlashMlaCommon::MLA_QUERY_HEADS_UPPER_BOUND) + "]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numHeadsKv != FlashMlaCommon::MLA_KV_HEADS) {
        OP_LOGE_FOR_INVALID_VALUE(FLASH_MLA_OP_NAME, "numHeadsKv", std::to_string(numHeadsKv),
                                  std::to_string(FlashMlaCommon::MLA_KV_HEADS));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (headDimQk != FlashMlaCommon::MLA_HEAD_DIM_QK) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "headDimQk", std::to_string(headDimQk),
                                              "MLA head_dim_qk (q/k_cache last dim, nope 512 + rope 64) must be " +
                                                  std::to_string(FlashMlaCommon::MLA_HEAD_DIM_QK));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (headDimV != FlashMlaCommon::MLA_HEAD_DIM_V) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            FLASH_MLA_OP_NAME, "headDimV", std::to_string(headDimV),
            "MLA head_dim_v (value/output width) must be " + std::to_string(FlashMlaCommon::MLA_HEAD_DIM_V));
        return ACLNN_ERR_PARAM_INVALID;
    }
    static const std::unordered_set<std::string> layoutQSet = {"TND", "BNSD", "BSND"};
    if (layoutQSet.count(layoutQ) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "layoutQ", layoutQ,
                                              "layoutQ only supports TND, BNSD, BSND");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight)
{
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;

    constexpr int64_t BAND_MASK = 4;
    static const std::unordered_set<int64_t> maskSet = {NO_MASK, CAUSAL_MASK, BAND_MASK};
    if (maskSet.count(maskMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "maskMode", std::to_string(maskMode),
                                              "maskMode only supports 0, 3, 4");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (winLeft < -1 || winLeft > INT32_MAX || winRight < -1 || winRight > INT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(FLASH_MLA_OP_NAME, "winLeft and winRight",
                                               std::to_string(winLeft) + ", " + std::to_string(winRight),
                                               "win_left and win_right must be in [-1, INT32_MAX]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maskMode != BAND_MASK && (winLeft != -1 || winRight != -1)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(FLASH_MLA_OP_NAME, "winLeft and winRight",
                                               std::to_string(winLeft) + ", " + std::to_string(winRight),
                                               "win_left and win_right must be -1 for mask_mode 0 or 3");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckExistency(int64_t maxSeqlenQ, const char* layoutQ,
                                                         const aclTensor* cuSeqlensQOptional,
                                                         const aclTensor* cacheSeqlensOptional,
                                                         const aclTensor* sequsedQOptional, const aclTensor* metadata,
                                                         int64_t& batchSize)
{
    if (metadata == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_MLA_OP_NAME, "metadata", "metadata must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (metadata->GetDataType() != op::DataType::DT_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(FLASH_MLA_OP_NAME, "metadata",
                                              op::ToString(metadata->GetDataType()).GetString(),
                                              "metadata dtype must be INT32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(FLASH_MLA_OP_NAME, "metadata",
                                     std::to_string(metadata->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDim(0) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_MLA_OP_NAME, "metadata",
                                                  std::to_string(metadata->GetViewShape().GetDim(0)),
                                                  "metadata shape (max_schedule_size,) must be positive");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!IsTensorExist(cuSeqlensQOptional) && !IsTensorExist(sequsedQOptional) && maxSeqlenQ == NONE_VALUE) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
                                              "maxSeqlenQ must not be " + std::to_string(maxSeqlenQ) +
                                                  " when cuSeqlensQOptional and sequsedQOptional are null or "
                                                  "empty tensors");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!IsTensorExist(cacheSeqlensOptional)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_MLA_OP_NAME, "cacheSeqlensOptional",
                                                 "cacheSeqlens should be provided, but got null or empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cacheSeqlensOptional->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(FLASH_MLA_OP_NAME, "cacheSeqlensOptional",
                                     std::to_string(cacheSeqlensOptional->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cacheSeqlensOptional->GetViewShape().GetDim(0) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_MLA_OP_NAME, "cacheSeqlensOptional",
                                                  std::to_string(cacheSeqlensOptional->GetViewShape().GetDim(0)),
                                                  "cacheSeqlens must not be an empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }
    batchSize = cacheSeqlensOptional->GetViewShape().GetDim(0);
    constexpr int64_t MIN_BATCH = 0;
    constexpr int64_t MAX_BATCH = 65536;
    if (batchSize <= MIN_BATCH || batchSize >= MAX_BATCH) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "batchSize", std::to_string(batchSize),
                                              "batchSize (derived from cacheSeqlens) must be between (" +
                                                  std::to_string(MIN_BATCH) + ", " + std::to_string(MAX_BATCH) + ")");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (strcmp(layoutQ, "TND") == 0) {
        if (!IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_MLA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is TND, cuSeqlensQOptional should be provided, "
                                                     "but got null");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(FLASH_MLA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is not TND, cuSeqlensQOptional should not be "
                                                     "provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckConsistency(int64_t batchSize, const aclTensor* cuSeqlensQOptional,
                                                           const aclTensor* cacheSeqlensOptional,
                                                           const aclTensor* sequsedQOptional)
{
    if (CheckSeqLens("cuSeqlensQ", true, batchSize, cuSeqlensQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens("cacheSeqlens", false, batchSize, cacheSeqlensOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens("sequsedQ", false, batchSize, sequsedQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckMetadataCapacity(const aclTensor* metadata, int64_t batchSize,
                                                                uint32_t aicCoreNum, uint32_t aivCoreNum)
{
    int64_t needWords = FlashMlaCommon::HEAD_METADATA_STRIDE +
                        batchSize * (static_cast<int64_t>(aicCoreNum) * FlashMlaCommon::FA_METADATA_STRIDE +
                                     static_cast<int64_t>(aivCoreNum) * FlashMlaCommon::FD_METADATA_STRIDE);
    int64_t actualWords = metadata->GetViewShape().GetDim(0);
    if (actualWords < needWords) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(FLASH_MLA_OP_NAME, "metadata", std::to_string(actualWords),
                                              "metadata buffer too small: " + std::to_string(actualWords) +
                                                  " words, required at least " + std::to_string(needWords) +
                                                  " words (capacity = ((aic " + std::to_string(aicCoreNum) + " + aiv " +
                                                  std::to_string(aivCoreNum) + ") * batch " +
                                                  std::to_string(batchSize) + " + 1) * 16, kv head num is 1 for MLA)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline bool FlashMlaMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return tensor != nullptr;
}

inline aclnnStatus FlashMlaMetadataCheck::CheckSeqLens(const char* name, bool isCu, int64_t batchSize,
                                                       const aclTensor* seqLens)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }

    if (seqLens->GetDataType() != op::DataType::DT_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(FLASH_MLA_OP_NAME, name, op::ToString(seqLens->GetDataType()).GetString(),
                                              std::string(name) + " dtype must be INT32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (seqLens->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(FLASH_MLA_OP_NAME, name, std::to_string(seqLens->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (seqLens->GetViewShape().GetDim(0) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_MLA_OP_NAME, name,
                                                  std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                  std::string(name) + " must not be an empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (isCu) {
        if (seqLens->GetViewShape().GetDim(0) != batchSize + 1) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_MLA_OP_NAME, name,
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      std::string(name) + " shape must be (batchSize+1,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (seqLens->GetViewShape().GetDim(0) != batchSize) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(FLASH_MLA_OP_NAME, name,
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      std::string(name) + " shape must be (batchSize,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif

#endif // FLASH_MLA_METADATA_CHECK_H
