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
 * \file quant_flash_mla_metadata_check.h
 * \brief QuantFlashMlaMetadata aclnn层参数校验
 */

#include <unordered_set>
#include <string>
#include "log/log.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/data_type_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

#ifdef __cplusplus
extern "C" {
#endif

class QuantFlashMlaMetadataCheck {
public:
    static inline aclnnStatus ParamsCheck(const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional,
                                          const aclTensor* sequsedQOptional, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                          int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                          int64_t quantMode, int64_t maskMode, const char* layoutQ,
                                          const aclTensor* metadata);

private:
    static constexpr const char* QUANT_FLASH_MLA_METADATA_OP_NAME = "aclnnQuantFlashMlaMetadata";

    static inline bool IsTensorExist(const aclTensor* tensor);

    static inline aclnnStatus CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens);

    // 校验基础属性: maxSeqlen / numHeads / headDim / quantMode / layout
    // 文档约束: num_heads_kv仅支持1(MLA KV_N=1); head_dim_qk仅支持576; head_dim_v仅支持512;
    // quantMode支持1(FP8_E4M3)/0(HIFLOAT8)/2(INT8, arch22); layout_q支持TND/BSND/BNSD(与主算子一致)
    // arch22(quant_mode=2)按npuarch区分校验: maxSeqlenQ<=32(仅非TND), numHeadsQ∈{1,2,4,8,16,32,64,128},
    // headDimQk==512(rope分离), layout_q∈{TND,BSH}
    static inline aclnnStatus CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                            int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV, int64_t quantMode,
                                            const char* layoutQ);

    // 校验 mask 参数组: maskMode 仅支持 0(NO_MASK)/3(CAUSAL)
    static inline aclnnStatus CheckMask(int64_t maskMode);

    // 校验参数存在性: metadata/cache_seqlens必须传入; TND时必须传cu_seqlens_q; 非TND时不可传cu_seqlens_q
    // 且seqused_q与max_seqlen_q至少提供其一
    static inline aclnnStatus CheckExistency(int64_t maxSeqlenQ, const char* layoutQ, const aclTensor* cacheSeqlens,
                                             const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional,
                                             const aclTensor* metadata);

    // 校验一致性: batchSize取自cache_seqlens shape; cache_seqlens/cu_seqlens_q/seqused_q
    // fp8/hif8仅支持int32, arch22(quant_mode=2)放行int32/int64
    static inline aclnnStatus CheckConsistency(int64_t quantMode, const aclTensor* cacheSeqlens,
                                               const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional);
};

inline aclnnStatus QuantFlashMlaMetadataCheck::ParamsCheck(
    const aclTensor* cacheSeqlens, const aclTensor* cuSeqlensQOptional, const aclTensor* sequsedQOptional,
    int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
    int64_t quantMode, int64_t maskMode, const char* layoutQ, const aclTensor* metadata)
{
    auto ret = CheckBaseAttr(maxSeqlenQ, maxSeqlenKv, numHeadsQ, numHeadsKv, headDimQk, headDimV, quantMode, layoutQ);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckMask(maskMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckExistency(maxSeqlenQ, layoutQ, cacheSeqlens, cuSeqlensQOptional, sequsedQOptional, metadata);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckConsistency(quantMode, cacheSeqlens, cuSeqlensQOptional, sequsedQOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

inline bool QuantFlashMlaMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return (tensor != nullptr) && (tensor->GetViewShape().GetDimNum() > 0) && (tensor->GetViewShape().GetDim(0) > 0) &&
           (tensor->GetData() != nullptr);
}

inline aclnnStatus QuantFlashMlaMetadataCheck::CheckBaseAttr(int64_t maxSeqlenQ, int64_t maxSeqlenKv, int64_t numHeadsQ,
                                                             int64_t numHeadsKv, int64_t headDimQk, int64_t headDimV,
                                                             int64_t quantMode, const char* layoutQ)
{
    constexpr int64_t A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR = 0;
    constexpr int64_t A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR = 1;
    constexpr int64_t MLA_INT8_FULLQUANT = 2;
    static const std::unordered_set<int64_t> quantModeSet = {A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR,
                                                             A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR,
                                                             MLA_INT8_FULLQUANT};
    if (quantModeSet.count(quantMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            QUANT_FLASH_MLA_METADATA_OP_NAME, "quantMode", std::to_string(quantMode),
            "quantMode only supports 0 (A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR), 1 "
            "(A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR) or 2 (MLA_INT8_FULLQUANT, arch22)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // A2/A5 场景按 npuArch 区分（npuArch 为唯一场景依据，与主算子 parser 交叉校验对齐）:
    // arch22(DAV_2201) 仅支持 quant_mode=2 (MLA_INT8_FULLQUANT); A5(DAV_3510/DAV_9201) 仅支持 0 (HIF8) / 1 (FP8)
    const bool isArch22 = op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
    if (isArch22 != (quantMode == MLA_INT8_FULLQUANT)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            QUANT_FLASH_MLA_METADATA_OP_NAME, "quantMode", std::to_string(quantMode),
            "quantMode=" + std::to_string(quantMode) + " does not match current NpuArch(" +
                std::to_string(static_cast<int32_t>(op::GetCurrentPlatformInfo().GetCurNpuArch())) +
                "): quant_mode=2 (MLA_INT8_FULLQUANT) is arch22 (Ascend910B/910_93) only, quant_mode=0/1 is A5 only");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (layoutQ == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "layoutQ",
                                                 "layoutQ must not be null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    // -1表示未传。fp8/hif8: 显式传入时序列长度非负, 上限16 (沿用上游#7143修复);
    // arch22(quant_mode=2) int8全量化(BSH): 必须显式传入 [1,32] (对齐IFA现状: 32 MTP最大QS, kernel 以其作为 s1
    // 切分粒度) arch22 int8 + TND: max_seqlen_q 无实际用途, 完全忽略(任意值均不影响结果与性能), 不做范围校验
    // 场景相关的存在性约束由 CheckExistency(特性交叉校验)负责
    if (isArch22) {
        const bool isTndInt8 = (strcmp(layoutQ, "TND") == 0);
        if (!isTndInt8 && (maxSeqlenQ < 1 || maxSeqlenQ > 32)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                QUANT_FLASH_MLA_METADATA_OP_NAME, "maxSeqlenQ", std::to_string(maxSeqlenQ),
                "maxSeqlenQ must be in range [1, 32] when layoutQ is BSH in MLA_INT8_FULLQUANT scenario");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (maxSeqlenQ != -1 && (maxSeqlenQ < 0 || maxSeqlenQ > 16)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "maxSeqlenQ",
                                                  std::to_string(maxSeqlenQ),
                                                  "maxSeqlenQ must be -1 or in range [0, 16]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (maxSeqlenKv != -1 && maxSeqlenKv < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "maxSeqlenKv",
                                              std::to_string(maxSeqlenKv),
                                              "maxSeqlenKv must be -1 or greater than or equal to 0");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (isArch22) {
        // arch22: 对齐IFA现状 G∈{1,2,4,8,16,32,64,128}
        static const std::unordered_set<int64_t> numHeadsQSetInt8 = {1, 2, 4, 8, 16, 32, 64, 128};
        if (numHeadsQSetInt8.count(numHeadsQ) == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                QUANT_FLASH_MLA_METADATA_OP_NAME, "numHeadsQ", std::to_string(numHeadsQ),
                "numHeadsQ must be one of {1,2,4,8,16,32,64,128} in MLA_INT8_FULLQUANT scenario");
            return ACLNN_ERR_PARAM_INVALID;
        }
        // arch22: rope分离, head_dim_qk为nope维度512
        if (headDimQk != 512) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                QUANT_FLASH_MLA_METADATA_OP_NAME, "headDimQk", std::to_string(headDimQk),
                "headDimQk only supports 512 (nope, rope split) in MLA_INT8_FULLQUANT scenario");
            return ACLNN_ERR_PARAM_INVALID;
        }
        static const std::unordered_set<std::string> layoutQSetInt8 = {"TND", "BSH"};
        if (layoutQSetInt8.count(layoutQ) == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "layoutQ", layoutQ,
                                                  "layoutQ only supports TND, BSH in MLA_INT8_FULLQUANT scenario");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        static const std::unordered_set<int64_t> numHeadsQSet = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};
        if (numHeadsQSet.count(numHeadsQ) == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "numHeadsQ",
                                                  std::to_string(numHeadsQ),
                                                  "numHeadsQ must be one of {1,2,4,6,8,12,16,24,32,48,64,96,128}");
            return ACLNN_ERR_PARAM_INVALID;
        }
        // 文档约束: head_dim_qk仅支持576(512+64rope), head_dim_v仅支持512
        if (headDimQk != 576) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "headDimQk",
                                                  std::to_string(headDimQk), "headDimQk only supports 576");
            return ACLNN_ERR_PARAM_INVALID;
        }
        static const std::unordered_set<std::string> layoutQSet = {"TND", "BSND", "BNSD"};
        if (layoutQSet.count(layoutQ) == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "layoutQ", layoutQ,
                                                  "layoutQ only supports TND, BSND, BNSD");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    // 文档约束: MLA场景KV共享单一latent头, num_heads_kv仅支持1
    if (numHeadsKv != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "numHeadsKv",
                                              std::to_string(numHeadsKv), "numHeadsKv only supports 1 in MLA scenario");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (headDimV != 512) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "headDimV", std::to_string(headDimV),
                                              "headDimV only supports 512");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashMlaMetadataCheck::CheckMask(int64_t maskMode)
{
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;

    static const std::unordered_set<int64_t> maskSet = {NO_MASK, CAUSAL_MASK};
    if (maskSet.count(maskMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "maskMode", std::to_string(maskMode),
                                              "maskMode only supports " + std::to_string(NO_MASK) + " (NO_MASK) and " +
                                                  std::to_string(CAUSAL_MASK) + " (CAUSAL)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashMlaMetadataCheck::CheckExistency(int64_t maxSeqlenQ, const char* layoutQ,
                                                              const aclTensor* cacheSeqlens,
                                                              const aclTensor* cuSeqlensQOptional,
                                                              const aclTensor* sequsedQOptional,
                                                              const aclTensor* metadata)
{
    if (metadata == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "metadata",
                                                 "metadata should be provided, but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (metadata->GetDataType() != ge::DT_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "metadata",
                                              op::ToString(metadata->GetDataType()).GetString(),
                                              "metadata only supports int32");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDimNum() != 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_MLA_METADATA_OP_NAME, "metadata",
                                     std::to_string(metadata->GetViewShape().GetDimNum()), "2");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (metadata->GetViewShape().GetDim(0) != 2 || metadata->GetViewShape().GetDim(1) <= 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "metadata",
                                              "[" + std::to_string(metadata->GetViewShape().GetDim(0)) + ", " +
                                                  std::to_string(metadata->GetViewShape().GetDim(1)) + "]",
                                              "metadata shape must be (2, maxScheduleSize)");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 文档约束: cache_seqlens为必选输入
    if (cacheSeqlens == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cacheSeqlens",
                                                 "cacheSeqlens must be provided in MLA scenario, but got null");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (strcmp(layoutQ, "TND") == 0) {
        // 文档约束: layout_q为TND时, cu_seqlens_q必须传入
        // (TND由cu_seqlens_q提供精确Q长度, 不强制seqused_q/max_seqlen_q)
        if (cuSeqlensQOptional == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is TND, cuSeqlensQOptional should be provided, "
                                                     "but got null");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    } else {
        // 文档约束: layout_q不为TND时, cu_seqlens_q不支持传入
        if (IsTensorExist(cuSeqlensQOptional)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                     "When layoutQ is not TND, cuSeqlensQOptional should not be "
                                                     "provided, but got non-null");
            return ACLNN_ERR_PARAM_INVALID;
        }
        // 文档约束: 非TND(BSND/BNSD)时, seqused_q与max_seqlen_q至少传入其中一个 (-1表示max_seqlen_q未传)
        if (maxSeqlenQ < 0 && !IsTensorExist(sequsedQOptional)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "maxSeqlenQ",
                                                  std::to_string(maxSeqlenQ),
                                                  "When layoutQ is not TND, at least one of maxSeqlenQ or "
                                                  "sequsedQOptional must be provided");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashMlaMetadataCheck::CheckConsistency(int64_t quantMode, const aclTensor* cacheSeqlens,
                                                                const aclTensor* cuSeqlensQOptional,
                                                                const aclTensor* sequsedQOptional)
{
    // quantMode 保留在签名中以维持调用侧稳定; 场景区分已改由 npuArch 承载(见上方 CheckBaseAttr 交叉校验)
    (void)quantMode;
    // 文档约束: cache_seqlens/cu_seqlens_q/seqused_q 全架构统一仅支持int32
    // （arch22 kernel 序列张量统一 int32 视图, int64 会被按 4 字节元素误读）
    if (cacheSeqlens != nullptr && cacheSeqlens->GetViewShape().GetDimNum() > 0) {
        const auto dtype = cacheSeqlens->GetDataType();
        if (dtype != ge::DT_INT32) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cacheSeqlens",
                                                  op::ToString(dtype).GetString(), "cacheSeqlens only supports int32");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (cuSeqlensQOptional != nullptr && cuSeqlensQOptional->GetViewShape().GetDimNum() > 0) {
        const auto dtype = cuSeqlensQOptional->GetDataType();
        if (dtype != ge::DT_INT32) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cuSeqlensQOptional",
                                                  op::ToString(dtype).GetString(),
                                                  "cuSeqlensQOptional only supports int32");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (sequsedQOptional != nullptr && sequsedQOptional->GetViewShape().GetDimNum() > 0) {
        const auto dtype = sequsedQOptional->GetDataType();
        if (dtype != ge::DT_INT32) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "sequsedQOptional",
                                                  op::ToString(dtype).GetString(),
                                                  "sequsedQOptional only supports int32");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // cache_seqlens为必选输入(CheckExistency已判空), batchSize直接取其shape首个维度
    if (cacheSeqlens->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_MLA_METADATA_OP_NAME, "cacheSeqlens",
                                     std::to_string(cacheSeqlens->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t batchSize = cacheSeqlens->GetViewShape().GetDim(0);
    if (batchSize <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cacheSeqlens",
                                                  std::to_string(batchSize),
                                                  "cacheSeqlens shape must be (batchSize,) with batchSize > 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (cacheSeqlens->GetData() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, "cacheSeqlens",
                                                 "cacheSeqlens data pointer must not be null");
        return ACLNN_ERR_PARAM_INVALID;
    }

    bool isCu = true;
    if (CheckSeqLens(isCu, batchSize, cuSeqlensQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckSeqLens(!isCu, batchSize, sequsedQOptional) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashMlaMetadataCheck::CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }
    const char* paramName = isCu ? "cuSeqlensQOptional" : "sequsedQOptional";

    if (seqLens->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(QUANT_FLASH_MLA_METADATA_OP_NAME, paramName,
                                     std::to_string(seqLens->GetViewShape().GetDimNum()), "1");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (isCu) {
        if (seqLens->GetViewShape().GetDim(0) != batchSize + 1) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, paramName,
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      "cuSeqlensQOptional shape must be (batchSize+1,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (seqLens->GetViewShape().GetDim(0) != batchSize) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, paramName,
                                                      std::to_string(seqLens->GetViewShape().GetDim(0)),
                                                      "sequsedQOptional shape must be (batchSize,)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (seqLens->GetData() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(QUANT_FLASH_MLA_METADATA_OP_NAME, paramName,
                                                 std::string(paramName) + " data pointer must not be null");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
