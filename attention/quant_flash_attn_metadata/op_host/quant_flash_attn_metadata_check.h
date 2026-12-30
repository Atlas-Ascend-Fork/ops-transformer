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
 * \file quant_flash_attn_metadata_check.h
 * \brief
 */

#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <string>
#include "log/log.h"
#include "opdev/format_utils.h"
#include "opdev/platform.h"
#include "opdev/op_log.h"
#include "opdev/data_type_utils.h"
#include "opdev/tensor_view_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

class QuantFlashAttnMetadataCheck {
public:
    static inline aclnnStatus ParamsCheck(const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
                                          const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional,
                                          int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                          int64_t numHeadsKv, int64_t headDim, int64_t headDimV, int64_t quantMode,
                                          int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ,
                                          const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
                                          bool isGradEnabled, const aclTensor* metadata);

private:
    static constexpr int64_t NONE_VALUE = -1;
    static constexpr int64_t A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 = 1;
    static constexpr int64_t INT8_QUANT_MODE = 12;
    static constexpr const char* QUANT_FLASH_ATTN_METADATA_OP_NAME = "aclnnQuantFlashAttnMetadata";

    static inline aclnnStatus CheckInt8Params(const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
                                              const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional,
                                              int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                              int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                              int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ,
                                              const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
                                              bool isGradEnabled, const aclTensor* metadata);

    static inline aclnnStatus CheckInt8MetadataAndLengths(bool paged, const aclTensor* cuSeqlensQOptional,
                                                          const aclTensor* cuSeqlensKvOptional,
                                                          const aclTensor* sequsedQOptional,
                                                          const aclTensor* sequsedKvOptional, int64_t maxSeqlenQ,
                                                          int64_t maxSeqlenKv, const char* layoutQ,
                                                          const char* layoutKv, const aclTensor* metadata);

    static inline bool IsTensorExist(const aclTensor* tensor);

    static inline aclnnStatus CheckRequiredSeqLens(const aclTensor* tensor, const char* name, const char* requirement);

    static inline aclnnStatus CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens, const char* name);

    // 校验基础属性：batchSize / maxSeqlen / numHeads / headDim / quantMode / layout
    static inline aclnnStatus CheckBaseAttr(int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                            int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                            int64_t quantMode, const char* layoutQ, const char* layoutQDescale,
                                            const char* layoutKv, const char* layoutOut, bool isGradEnabled);
    // 校验 mask 参数组: maskMode 支持 0/3/4, winLeft/winRight 在 [-1, INT32_MAX] 内
    static inline aclnnStatus CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight, int64_t quantMode,
                                        bool isGradEnabled);

    // 校验参数存在性: metadata 必须传入; TND 时必须传 cu_seqlens, 非 TND 时不可传 cu_seqlens 且
    // max_seqlen/seqused 至少提供一个
    static inline aclnnStatus CheckExistency(int64_t maxSeqlenQ, int64_t maxSeqlenKv, const char* layoutQ,
                                             const char* layoutKv, const aclTensor* cuSeqlensQOptional,
                                             const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
                                             const aclTensor* sequsedKvOptional, const aclTensor* metadata);

    // 校验一致性: seqLens 形状与 batchSize 匹配; numHeadsQ 必须能被 numHeadsKv 整除
    static inline aclnnStatus CheckConsistency(int64_t batchSize, int64_t numHeadsQ, int64_t numHeadsKv,
                                               const aclTensor* cuSeqlensQOptional,
                                               const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
                                               const aclTensor* sequsedKvOptional);
};

inline aclnnStatus QuantFlashAttnMetadataCheck::ParamsCheck(
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
    int64_t numHeadsKv, int64_t headDim, int64_t headDimV, int64_t quantMode, int64_t maskMode, int64_t winLeft,
    int64_t winRight, const char* layoutQ, const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
    bool isGradEnabled, const aclTensor* metadata)
{
    if (quantMode == INT8_QUANT_MODE) {
        return CheckInt8Params(cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional, sequsedKvOptional, batchSize,
                               maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDim, headDimV, maskMode, winLeft,
                               winRight, layoutQ, layoutQDescale, layoutKv, layoutOut, isGradEnabled, metadata);
    }
    auto ret = CheckBaseAttr(batchSize, maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDim, headDimV, quantMode,
                             layoutQ, layoutQDescale, layoutKv, layoutOut, isGradEnabled);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckMask(maskMode, winLeft, winRight, quantMode, isGradEnabled);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckExistency(maxSeqlenQ, maxSeqlenKv, layoutQ, layoutKv, cuSeqlensQOptional, cuSeqlensKvOptional,
                         sequsedQOptional, sequsedKvOptional, metadata);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckConsistency(batchSize, numHeadsQ, numHeadsKv, cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional,
                           sequsedKvOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckInt8Params(
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
    int64_t numHeadsKv, int64_t headDim, int64_t headDimV, int64_t maskMode, int64_t winLeft, int64_t winRight,
    const char* layoutQ, const char* layoutQDescale, const char* layoutKv, const char* layoutOut, bool isGradEnabled,
    const aclTensor* metadata)
{
    constexpr int64_t MAX_HEAD_DIM = 256;
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;
    const bool paged = layoutKv != nullptr && (strcmp(layoutKv, "PA_BNBD") == 0 || strcmp(layoutKv, "PA_BBND") == 0 ||
                                               strcmp(layoutKv, "PA_NZ") == 0);
    if (numHeadsQ <= 0 || numHeadsKv <= 0 || numHeadsQ % numHeadsKv != 0 || headDim <= 0 || headDim > MAX_HEAD_DIM ||
        headDimV != headDim || isGradEnabled) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ, numHeadsKv, headDim, headDimV and isGradEnabled",
            std::to_string(numHeadsQ) + ", " + std::to_string(numHeadsKv) + ", " + std::to_string(headDim) + ", " +
                std::to_string(headDimV) + ", " + std::to_string(isGradEnabled),
            "Invalid INT8 metadata head count, head dimension or gradient mode");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maskMode != NO_MASK && maskMode != CAUSAL_MASK) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "maskMode", std::to_string(maskMode),
                                              "INT8 metadata only supports mask modes 0 and 3");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (paged) {
        const auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
        if (socVersion != op::SocVersion::ASCEND910B && socVersion != op::SocVersion::ASCEND910_93) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "socVersion",
                                                  std::to_string(static_cast<uint32_t>(socVersion)),
                                                  "Paged INT8 metadata is only supported on A2/A3");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (batchSize <= 0 || maxSeqlenQ < NONE_VALUE || (maxSeqlenKv != NONE_VALUE && maxSeqlenKv <= 0)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "batchSize, maxSeqlenQ and maxSeqlenKv",
                std::to_string(batchSize) + ", " + std::to_string(maxSeqlenQ) + ", " + std::to_string(maxSeqlenKv),
                "Paged INT8 metadata requires positive batch and valid sequence bounds");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (layoutQ == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ",
                                                     "layoutQ must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (layoutQDescale == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQDescale",
                                                     "layoutQDescale must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (layoutOut == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutOut",
                                                     "layoutOut must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (strcmp(layoutQ, "TND") != 0 || strcmp(layoutQDescale, "NT") != 0 || strcmp(layoutOut, "TND") != 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ, layoutQDescale and layoutOut",
                std::string(layoutQ) + ", " + std::string(layoutQDescale) + ", " + std::string(layoutOut),
                "Paged INT8 metadata requires TND query/output and NT query descale layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (numHeadsQ > INT32_MAX || numHeadsKv > INT32_MAX || maxSeqlenQ < NONE_VALUE || maxSeqlenQ > INT32_MAX ||
            maxSeqlenKv < NONE_VALUE || maxSeqlenKv > INT32_MAX) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ, numHeadsKv, maxSeqlenQ and maxSeqlenKv",
                std::to_string(numHeadsQ) + ", " + std::to_string(numHeadsKv) + ", " + std::to_string(maxSeqlenQ) +
                    ", " + std::to_string(maxSeqlenKv),
                "Invalid full INT8 metadata attributes");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (winLeft < NONE_VALUE || winLeft > INT32_MAX || winRight < NONE_VALUE || winRight > INT32_MAX) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "winLeft and winRight",
                                                   std::to_string(winLeft) + ", " + std::to_string(winRight),
                                                   "INT8 metadata window distances must be in [-1, INT32_MAX]");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (layoutQ == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ",
                                                     "layoutQ must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (layoutQDescale == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQDescale",
                                                     "layoutQDescale must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (layoutKv == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutKv",
                                                     "layoutKv must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        if (layoutOut == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutOut",
                                                     "layoutOut must not be null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
        const auto denseLayout = [](const char* layout) {
            return strcmp(layout, "BNSD") == 0 || strcmp(layout, "BSND") == 0 || strcmp(layout, "TND") == 0;
        };
        if (!denseLayout(layoutQ) || !denseLayout(layoutKv) || !denseLayout(layoutOut)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ, layoutKv and layoutOut",
                std::string(layoutQ) + ", " + std::string(layoutKv) + ", " + std::string(layoutOut),
                "INT8 metadata requires BNSD/BSND or TND layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const bool packed = strcmp(layoutQ, "TND") == 0;
        if (packed != (strcmp(layoutKv, "TND") == 0) || packed != (strcmp(layoutOut, "TND") == 0)) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ, layoutKv and layoutOut",
                std::string(layoutQ) + ", " + std::string(layoutKv) + ", " + std::string(layoutOut),
                "INT8 metadata cannot mix TND and dense layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (packed) {
            constexpr const char* requirement = "INT8 TND metadata requires cumulative lengths [B+1]";
            auto ret = CheckRequiredSeqLens(cuSeqlensQOptional, "cuSeqlensQOptional", requirement);
            if (ret != ACLNN_SUCCESS) {
                return ret;
            }
            ret = CheckRequiredSeqLens(cuSeqlensKvOptional, "cuSeqlensKvOptional", requirement);
            if (ret != ACLNN_SUCCESS) {
                return ret;
            }
            if (cuSeqlensQOptional->GetViewShape().GetDimNum() != 1) {
                OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional",
                                             std::to_string(cuSeqlensQOptional->GetViewShape().GetDimNum()), "1");
                return ACLNN_ERR_PARAM_INVALID;
            }
            if (cuSeqlensQOptional->GetViewShape().GetDim(0) < 2) {
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                          std::to_string(cuSeqlensQOptional->GetViewShape().GetDim(0)),
                                                          "INT8 TND metadata requires cumulative lengths [B+1]");
                return ACLNN_ERR_PARAM_INVALID;
            }
            const int64_t inferredBatch = cuSeqlensQOptional->GetViewShape().GetDim(0) - 1;
            if (batchSize != NONE_VALUE && batchSize != inferredBatch) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    QUANT_FLASH_ATTN_METADATA_OP_NAME, "batchSize", std::to_string(batchSize),
                    "INT8 metadata batch must match the batch inferred from cuSeqlensQOptional: " +
                        std::to_string(inferredBatch));
                return ACLNN_ERR_PARAM_INVALID;
            }
            batchSize = inferredBatch;
        } else {
            if (IsTensorExist(cuSeqlensQOptional) || IsTensorExist(cuSeqlensKvOptional)) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    QUANT_FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional and cuSeqlensKvOptional",
                    "INT8 dense metadata does not accept cuSeqlensQOptional or cuSeqlensKvOptional");
                return ACLNN_ERR_PARAM_INVALID;
            }
            if ((!IsTensorExist(sequsedQOptional) && maxSeqlenQ <= 0) ||
                (!IsTensorExist(sequsedKvOptional) && maxSeqlenKv <= 0)) {
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    QUANT_FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ and maxSeqlenKv",
                    std::to_string(maxSeqlenQ) + ", " + std::to_string(maxSeqlenKv),
                    "INT8 dense metadata requires max_seqlen or seqused on each side");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
        if (batchSize <= 0 || batchSize >= INT32_MAX) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "batchSize",
                                                  std::to_string(batchSize),
                                                  "INT8 metadata requires a positive INT32 batch size");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    auto ret = CheckInt8MetadataAndLengths(paged, cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional,
                                           sequsedKvOptional, maxSeqlenQ, maxSeqlenKv, layoutQ, layoutKv, metadata);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return CheckConsistency(batchSize, numHeadsQ, numHeadsKv, cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional,
                            sequsedKvOptional);
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckInt8MetadataAndLengths(
    bool paged, const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
    const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
    const char* layoutQ, const char* layoutKv, const aclTensor* metadata)
{
    constexpr int64_t METADATA_RANK = 2;
    constexpr int64_t METADATA_ROWS = 2;
    constexpr uint32_t PAGED_METADATA_WORDS = 4096U;

    if (metadata == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                                 "metadata should be provided, but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (metadata->GetDataType() != op::DataType::DT_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                              op::ToString(metadata->GetDataType()).GetString(),
                                              "INT8 metadata dtype must be INT32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!paged && metadata->GetStorageFormat() != ge::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                               std::to_string(static_cast<int32_t>(metadata->GetStorageFormat())),
                                               "INT8 metadata storage format must be ND");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!op::IsContiguous(metadata)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                                 "INT8 metadata must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDimNum() != METADATA_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                     std::to_string(metadata->GetViewShape().GetDimNum()),
                                     std::to_string(METADATA_RANK));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDim(0) != METADATA_ROWS || metadata->GetViewShape().GetDim(1) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                                  "(" + std::to_string(metadata->GetViewShape().GetDim(0)) + ", " +
                                                      std::to_string(metadata->GetViewShape().GetDim(1)) + ")",
                                                  "INT8 metadata requires a contiguous INT32 buffer with shape (2, L)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (paged) {
        if (metadata->GetViewShape().GetDim(1) < PAGED_METADATA_WORDS) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata", std::to_string(metadata->GetViewShape().GetDim(1)),
                "Paged INT8 metadata requires at least " + std::to_string(PAGED_METADATA_WORDS) + " words per row");
            return ACLNN_ERR_PARAM_INVALID;
        }
        auto ret = CheckExistency(maxSeqlenQ, maxSeqlenKv, layoutQ, layoutKv, cuSeqlensQOptional, cuSeqlensKvOptional,
                                  sequsedQOptional, sequsedKvOptional, metadata);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }
    struct LengthInput {
        const aclTensor* tensor;
        const char* name;
    };
    const LengthInput inputs[] = {{cuSeqlensQOptional, "cuSeqlensQOptional"},
                                  {cuSeqlensKvOptional, "cuSeqlensKvOptional"},
                                  {sequsedQOptional, "sequsedQOptional"},
                                  {sequsedKvOptional, "sequsedKvOptional"}};
    for (const auto& input : inputs) {
        const auto* lengths = input.tensor;
        if (!IsTensorExist(lengths)) {
            continue;
        }
        if (lengths->GetDataType() != op::DataType::DT_INT32) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, input.name,
                                                  op::ToString(lengths->GetDataType()).GetString(),
                                                  "INT8 length tensors must be INT32");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (!paged && lengths->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, input.name,
                                                   std::to_string(static_cast<int32_t>(lengths->GetStorageFormat())),
                                                   "INT8 length tensors must be ND for non-paged layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (!paged && !op::IsContiguous(lengths)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, input.name,
                                                     "INT8 length tensors must be contiguous for non-paged layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

inline bool QuantFlashAttnMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return (tensor != nullptr) && (tensor->GetViewShape().GetDimNum() > 0) && (tensor->GetViewShape().GetDim(0) > 0) &&
           (tensor->GetData() != nullptr);
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckRequiredSeqLens(const aclTensor* tensor, const char* name,
                                                                     const char* requirement)
{
    if (tensor == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, name,
                                                 std::string(requirement) + ", but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!IsTensorExist(tensor)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, name,
                                                 std::string(requirement) + ", but the tensor is empty or has no data");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckBaseAttr(int64_t batchSize, int64_t maxSeqlenQ,
                                                              int64_t maxSeqlenKv, int64_t numHeadsQ,
                                                              int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                                              int64_t quantMode, const char* layoutQ,
                                                              const char* layoutQDescale, const char* layoutKv,
                                                              const char* layoutOut, bool isGradEnabled)
{
    (void)isGradEnabled;
    // layout 为必选属性字符串, 判空需先于任何字符串构造/集合查询, 避免 std::string 构造 nullptr 抛出未捕获异常
    if (layoutQ == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ",
                                                 "layoutQ must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (layoutQDescale == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQDescale",
                                                 "layoutQDescale must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (layoutKv == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutKv",
                                                 "layoutKv must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (layoutOut == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutOut",
                                                 "layoutOut must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (batchSize != NONE_VALUE && batchSize <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "batchSize", std::to_string(batchSize),
                                              "batchSize must be -1 or greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    constexpr int64_t A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32 = 0;
    constexpr int64_t A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 = 6;
    constexpr int64_t A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16 = 7;
    constexpr int64_t A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16 = 10;
    static const std::unordered_set<int64_t> quantModeSet = {
        A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32, A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32,
        A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32,
        A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16, A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16};
    if (quantModeSet.count(quantMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "quantMode", std::to_string(quantMode),
            "quantMode only supports 0 (A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32), "
            "1 (A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32), "
            "6 (A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32), "
            "7 (A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16), 10 (A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16) "
            "and 12 (INT8)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 文档约束(单参数校验): max_seqlen_q / max_seqlen_kv 值域为 -1(默认,表示未传) 或 >=0(有效值)
    // 场景相关的存在性约束由 CheckExistency(特性交叉校验)负责: 非TND时与seqused_q/kv至少传1个
    if (maxSeqlenQ != NONE_VALUE && maxSeqlenQ < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
            "maxSeqlenQ must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (maxSeqlenKv != NONE_VALUE && maxSeqlenKv < 0) {
        OP_LOGE_FOR_INVALID_VALUE(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenKv", std::to_string(maxSeqlenKv),
            "maxSeqlenKv must be " + std::to_string(NONE_VALUE) + " or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (numHeadsQ <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ", std::to_string(numHeadsQ),
                                              "numHeadsQ must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numHeadsKv <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "numHeadsKv",
                                              std::to_string(numHeadsKv), "numHeadsKv must be greater than 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    constexpr int64_t HEAD_DIM_64 = 64;
    constexpr int64_t HEAD_DIM_72 = 72;
    constexpr int64_t HEAD_DIM_128 = 128;
    constexpr int64_t HEAD_DIM_192 = 192;
    constexpr int64_t HEAD_DIM_256 = 256;
    constexpr int64_t HEAD_DIM_512 = 512;
    static const std::unordered_set<int64_t> headDimSet = {HEAD_DIM_64,  HEAD_DIM_72,  HEAD_DIM_128,
                                                           HEAD_DIM_192, HEAD_DIM_256, HEAD_DIM_512};
    if (headDimSet.count(headDim) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "headDim", std::to_string(headDim),
                                              "headDim only supports 64, 72, 128, 192, 256, 512");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 校验 headDimV: 仅 (headDim=192, headDimV=128) 允许异值, 其余仍要求 headDimV == headDim
    if (!(headDim == HEAD_DIM_192 && headDimV == HEAD_DIM_128) && headDimV != headDim) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "headDim and headDimV",
                                               std::to_string(headDim) + ", " + std::to_string(headDimV),
                                               "headDimV must be equal to headDim, or be 128 when headDim is 192");
        return ACLNN_ERR_PARAM_INVALID;
    }

    static const std::unordered_set<std::string> layoutQSet = {"BSND", "TND", "BNSD", "NTD"};
    if (layoutQSet.count(layoutQ) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
                                              "layoutQ only supports BSND, TND, BNSD, NTD");
        return ACLNN_ERR_PARAM_INVALID;
    }

    static const std::unordered_set<std::string> layoutQDescaleSet = {"BSND", "TND", "BNSD", "N2TGD", "NT", "BN2SGD"};
    if (layoutQDescaleSet.count(layoutQDescale) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQDescale", layoutQDescale,
                                              "layoutQDescale only supports BSND, TND, BNSD, N2TGD, NT, BN2SGD");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 仅 arch35 MxFP8 的 layout_q=TND 时支持 headDim=512
    if (headDim == HEAD_DIM_512) {
        const auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
        if (npuArch != NpuArch::DAV_3510) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "npuArch",
                                                  std::to_string(static_cast<uint32_t>(npuArch)),
                                                  "D=512 requires arch35 (DAV_3510)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (quantMode != A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "quantMode",
                                                  std::to_string(quantMode), "D=512 requires MxFP8 quant mode");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (strcmp(layoutQ, "TND") != 0 || strcmp(layoutOut, "TND") != 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ and layoutOut",
                                                   std::string(layoutQ) + ", " + std::string(layoutOut),
                                                   "MxFP8 D=512 requires TND query and output layouts");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (strcmp(layoutKv, "TND") != 0 && strcmp(layoutKv, "PA_BBND") != 0 && strcmp(layoutKv, "PA_BNBD") != 0 &&
            strcmp(layoutKv, "PA_NZ") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutKv", layoutKv,
                                                  "MxFP8 D=512 requires TND, PA_BBND, PA_BNBD or PA_NZ KV");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // 一致性校验: MxFP8 场景下 layout_q_descale 与 layout_q 必须一一匹配, 否则 kernel 会按错误排布解析 scale
    if (quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) {
        if (strcmp(layoutQDescale, "TND") == 0 || strcmp(layoutQDescale, "N2TGD") == 0) {
            if (strcmp(layoutQ, "TND") != 0) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
                                                      "When quantMode is " + std::to_string(quantMode) +
                                                          " (MxFP8) and layoutQDescale is " +
                                                          std::string(layoutQDescale) + ", layoutQ must be TND");
                return ACLNN_ERR_PARAM_INVALID;
            }
        } else if (strcmp(layoutQDescale, "BNSD") == 0) {
            if (strcmp(layoutQ, "BNSD") != 0) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
                                                      "When quantMode is " + std::to_string(quantMode) +
                                                          " (MxFP8) and layoutQDescale is " +
                                                          std::string(layoutQDescale) + ", layoutQ must be BNSD");
                return ACLNN_ERR_PARAM_INVALID;
            }
        } else if (strcmp(layoutQDescale, "BSND") == 0 || strcmp(layoutQDescale, "BN2SGD") == 0) {
            if (strcmp(layoutQ, "BSND") != 0) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
                                                      "When quantMode is " + std::to_string(quantMode) +
                                                          " (MxFP8) and layoutQDescale is " +
                                                          std::string(layoutQDescale) + ", layoutQ must be BSND");
                return ACLNN_ERR_PARAM_INVALID;
            }
        } else {
            if (strcmp(layoutQDescale, "NT") == 0) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQDescale", layoutQDescale,
                    "When quantMode is " + std::to_string(quantMode) + " (MxFP8), layoutQDescale " +
                        std::string(layoutQDescale) + " is not supported");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }

    static const std::unordered_set<std::string> layoutKvSet = {"BSND", "TND", "BNSD", "PA_BNBD", "PA_BBND", "PA_NZ"};
    if (layoutKvSet.count(layoutKv) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutKv", layoutKv,
                                              "layoutKv only supports BSND, TND, BNSD, PA_BNBD, PA_BBND, PA_NZ");
        return ACLNN_ERR_PARAM_INVALID;
    }

    static const std::unordered_set<std::string> layoutOutSet = {"BSND", "TND", "BNSD"};
    if (layoutOutSet.count(layoutOut) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutOut", layoutOut,
                                              "layoutOut only supports BSND, TND, BNSD");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 一致性校验: MxFP8 (quantMode=1) 场景下 layout_out 支持 TND/BNSD/BSND
    if (quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 && strcmp(layoutOut, "TND") != 0 &&
        strcmp(layoutOut, "BNSD") != 0 && strcmp(layoutOut, "BSND") != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutOut", layoutOut,
            "When quantMode is " + std::to_string(quantMode) + " (MxFP8), layoutOut only supports TND, BNSD and BSND");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 一致性校验: MxFP8 (quantMode=1) 场景下 layout_q 支持 TND/BNSD/BSND
    if (quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 && strcmp(layoutQ, "TND") != 0 &&
        strcmp(layoutQ, "BNSD") != 0 && strcmp(layoutQ, "BSND") != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            QUANT_FLASH_ATTN_METADATA_OP_NAME, "layoutQ", layoutQ,
            "When quantMode is " + std::to_string(quantMode) + " (MxFP8), layoutQ only supports TND, BNSD and BSND");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight,
                                                          int64_t quantMode, bool isGradEnabled)
{
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;
    constexpr int64_t SLIDING_WINDOW = 4;

    static const std::unordered_set<int64_t> maskSet = {NO_MASK, CAUSAL_MASK, SLIDING_WINDOW};
    if (maskSet.count(maskMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "maskMode", std::to_string(maskMode),
                                              "maskMode only supports 0, 3, 4");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (winLeft < NONE_VALUE || winLeft > INT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "winLeft", std::to_string(winLeft),
                                              "winLeft must be in [-1, INT32_MAX]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (winRight < NONE_VALUE || winRight > INT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "winRight", std::to_string(winRight),
                                              "winRight must be in [-1, INT32_MAX]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 非maskMode = 4 (SLIDING_WINDOW) 场景下 winLeft 和 winRight 必须为 -1
    if (maskMode != SLIDING_WINDOW) {
        if (winLeft != NONE_VALUE || winRight != NONE_VALUE) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "winLeft and winRight",
                std::to_string(winLeft) + ", " + std::to_string(winRight),
                "When maskMode is not 4 (SLIDING_WINDOW), winLeft and winRight must be -1");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (!isGradEnabled) {
        if (quantMode != A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "quantMode",
                                                  std::to_string(quantMode),
                                                  "Forward maskMode 4 requires MXFP8 (quantMode 1)");
            return ACLNN_ERR_PARAM_INVALID;
        }
        const auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
        if (npuArch != NpuArch::DAV_3510) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "npuArch",
                                                  std::to_string(static_cast<uint32_t>(npuArch)),
                                                  "Forward MXFP8 maskMode 4 is only supported on DAV_3510");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckExistency(
    int64_t maxSeqlenQ, int64_t maxSeqlenKv, const char* layoutQ, const char* layoutKv,
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, const aclTensor* metadata)
{
    if (metadata == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "metadata",
                                                 "metadata should be provided, but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (strcmp(layoutQ, "TND") == 0 || strcmp(layoutQ, "NTD") == 0) {
        // 文档约束: layout_q为TND或NTD时, cu_seqlens_q必须传入, seqused_q与max_seqlen_q可选
        auto ret = CheckRequiredSeqLens(cuSeqlensQOptional, "cuSeqlensQOptional",
                                        "When layoutQ is TND or NTD, cuSeqlensQOptional must be provided");
        if (ret != ACLNN_SUCCESS) {
            return ret;
        }
    } else {
        // 文档约束: layout_q不为TND/NTD时, cu_seqlens_q不支持传入
        if (IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensQOptional",
                "When layoutQ is not TND or NTD, cuSeqlensQOptional should not be provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }
        // 文档约束: layout_q不为TND/NTD时, seqused_q与max_seqlen_q至少传入其中一个 (-1表示max_seqlen_q未传)
        if (maxSeqlenQ < 0 && !IsTensorExist(sequsedQOptional)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
                "When layoutQ is not TND or NTD, at least one of maxSeqlenQ or sequsedQOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (strcmp(layoutKv, "TND") == 0) {
        // 文档约束: layout_kv为TND时, cu_seqlens_kv必须传入, seqused_kv与max_seqlen_kv可选
        auto ret = CheckRequiredSeqLens(cuSeqlensKvOptional, "cuSeqlensKvOptional",
                                        "When layoutKv is TND, cuSeqlensKvOptional must be provided");
        if (ret != ACLNN_SUCCESS) {
            return ret;
        }
    } else {
        // 文档约束: layout_kv不为TND时, cu_seqlens_kv不支持传入
        if (IsTensorExist(cuSeqlensKvOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                QUANT_FLASH_ATTN_METADATA_OP_NAME, "cuSeqlensKvOptional",
                "When layoutKv is not TND, cuSeqlensKvOptional should not be provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }

        // 判断是否为PA场景 (PA_BBND/PA_BNBD/PA_NZ)
        bool isPaLayout =
            (strcmp(layoutKv, "PA_BBND") == 0 || strcmp(layoutKv, "PA_BNBD") == 0 || strcmp(layoutKv, "PA_NZ") == 0);
        if (isPaLayout) {
            // 文档约束: layout_kv为PA场景时, seqused_kv必须传入
            auto ret =
                CheckRequiredSeqLens(sequsedKvOptional, "sequsedKvOptional",
                                     "When layoutKv is PA (PA_BBND/PA_BNBD/PA_NZ), sequsedKvOptional must be provided");
            if (ret != ACLNN_SUCCESS) {
                return ret;
            }
        } else {
            // 文档约束: layout_kv不为TND且不为PA场景时, seqused_kv与max_seqlen_kv至少传入其中一个
            // (-1表示max_seqlen_kv未传)
            if (maxSeqlenKv < 0 && !IsTensorExist(sequsedKvOptional)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    QUANT_FLASH_ATTN_METADATA_OP_NAME, "maxSeqlenKv", std::to_string(maxSeqlenKv),
                    "When layoutKv is not TND and not PA, at least one of maxSeqlenKv or sequsedKv must be provided");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckConsistency(
    int64_t batchSize, int64_t numHeadsQ, int64_t numHeadsKv, const aclTensor* cuSeqlensQOptional,
    const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional)
{
    if (batchSize <= 0) {
        return ACLNN_SUCCESS;
    }

    bool isCu = true;
    if (CheckSeqLens(isCu, batchSize, cuSeqlensQOptional, "cuSeqlensQOptional") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(isCu, batchSize, cuSeqlensKvOptional, "cuSeqlensKvOptional") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(!isCu, batchSize, sequsedQOptional, "sequsedQOptional") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(!isCu, batchSize, sequsedKvOptional, "sequsedKvOptional") != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (numHeadsQ % numHeadsKv != 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, "numHeadsQ and numHeadsKv",
                                               std::to_string(numHeadsQ) + ", " + std::to_string(numHeadsKv),
                                               "numHeadsQ must be divisible by numHeadsKv");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens,
                                                             const char* name)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }

    if (seqLens->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_ATTN_METADATA_OP_NAME, name,
                                     std::to_string(seqLens->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (isCu) {
        if (seqLens->GetViewShape().GetDim(0) != batchSize + 1) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, name,
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      "cuSeqLens shape must be (batchSize+1,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (seqLens->GetViewShape().GetDim(0) != batchSize) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_ATTN_METADATA_OP_NAME, name,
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
