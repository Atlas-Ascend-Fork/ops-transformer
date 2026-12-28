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
    static constexpr int64_t A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 = 1;
    static constexpr int64_t INT8_QUANT_MODE = 12;

    static inline aclnnStatus CheckInt8Params(const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional,
                                              const aclTensor* sequsedQOptional, const aclTensor* sequsedKvOptional,
                                              int64_t batchSize, int64_t maxSeqlenQ, int64_t maxSeqlenKv,
                                              int64_t numHeadsQ, int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                              int64_t maskMode, int64_t winLeft, int64_t winRight, const char* layoutQ,
                                              const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
                                              bool isGradEnabled, const aclTensor* metadata);

    static inline bool IsTensorExist(const aclTensor* tensor);

    static inline aclnnStatus CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens);

    // 校验基础属性：batchSize / maxSeqlen / numHeads / headDim / quantMode / layout
    // 文档约束: headDim 仅支持 64/128; quantMode 当前仅支持 1（A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32）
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
    constexpr int64_t METADATA_RANK = 2;
    constexpr int64_t METADATA_ROWS = 2;
    constexpr uint32_t PAGED_METADATA_WORDS = 4096U;
    const bool paged = layoutKv != nullptr && (strcmp(layoutKv, "PA_BNBD") == 0 || strcmp(layoutKv, "PA_BBND") == 0 ||
                                               strcmp(layoutKv, "PA_NZ") == 0);
    CHECK_COND(numHeadsQ > 0 && numHeadsKv > 0 && numHeadsQ % numHeadsKv == 0 && headDim > 0 &&
                   headDim <= MAX_HEAD_DIM && headDimV == headDim && !isGradEnabled,
               ACLNN_ERR_PARAM_INVALID, "Invalid INT8 metadata head count, head dimension or gradient mode");
    CHECK_COND(maskMode == NO_MASK || maskMode == CAUSAL_MASK, ACLNN_ERR_PARAM_INVALID,
               "INT8 metadata only supports mask modes 0 and 3");
    if (paged) {
        const auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
        CHECK_COND(socVersion == op::SocVersion::ASCEND910B || socVersion == op::SocVersion::ASCEND910_93,
                   ACLNN_ERR_PARAM_INVALID, "Paged INT8 metadata is only supported on A2/A3");
        CHECK_COND(batchSize > 0 && maxSeqlenQ >= -1 && (maxSeqlenKv == -1 || maxSeqlenKv > 0), ACLNN_ERR_PARAM_INVALID,
                   "Paged INT8 metadata requires positive batch and valid sequence bounds");
        CHECK_COND(
            layoutQ != nullptr && layoutQDescale != nullptr && layoutOut != nullptr && strcmp(layoutQ, "TND") == 0 &&
                strcmp(layoutQDescale, "NT") == 0 && strcmp(layoutOut, "TND") == 0,
            ACLNN_ERR_PARAM_INVALID, "Paged INT8 metadata requires TND query/output and NT query descale layouts");
    } else {
        CHECK_COND(numHeadsQ <= INT32_MAX && numHeadsKv <= INT32_MAX && maxSeqlenQ >= -1 && maxSeqlenQ <= INT32_MAX &&
                       maxSeqlenKv >= -1 && maxSeqlenKv <= INT32_MAX,
                   ACLNN_ERR_PARAM_INVALID, "Invalid full INT8 metadata attributes");
        CHECK_COND(winLeft >= -1 && winLeft <= INT32_MAX && winRight >= -1 && winRight <= INT32_MAX,
                   ACLNN_ERR_PARAM_INVALID, "INT8 metadata window distances must be in [-1, INT32_MAX]");
        const auto denseLayout = [](const char* layout) {
            return layout != nullptr &&
                   (strcmp(layout, "BNSD") == 0 || strcmp(layout, "BSND") == 0 || strcmp(layout, "TND") == 0);
        };
        CHECK_COND(denseLayout(layoutQ) && denseLayout(layoutKv) && denseLayout(layoutOut), ACLNN_ERR_PARAM_INVALID,
                   "INT8 metadata requires BNSD/BSND or TND layouts");
        const bool packed = strcmp(layoutQ, "TND") == 0;
        CHECK_COND(packed == (strcmp(layoutKv, "TND") == 0) && packed == (strcmp(layoutOut, "TND") == 0),
                   ACLNN_ERR_PARAM_INVALID, "INT8 metadata cannot mix TND and dense layouts");
        if (packed) {
            CHECK_COND(IsTensorExist(cuSeqlensQOptional) && IsTensorExist(cuSeqlensKvOptional) &&
                           cuSeqlensQOptional->GetViewShape().GetDimNum() == 1 &&
                           cuSeqlensQOptional->GetViewShape().GetDim(0) >= 2,
                       ACLNN_ERR_PARAM_INVALID, "INT8 TND metadata requires cumulative lengths [B+1]");
            const int64_t inferredBatch = cuSeqlensQOptional->GetViewShape().GetDim(0) - 1;
            CHECK_COND(batchSize == -1 || batchSize == inferredBatch, ACLNN_ERR_PARAM_INVALID,
                       "INT8 metadata batch does not match cumulative lengths");
            batchSize = inferredBatch;
        } else {
            CHECK_COND(!IsTensorExist(cuSeqlensQOptional) && !IsTensorExist(cuSeqlensKvOptional) &&
                           (IsTensorExist(sequsedQOptional) || maxSeqlenQ > 0) &&
                           (IsTensorExist(sequsedKvOptional) || maxSeqlenKv > 0),
                       ACLNN_ERR_PARAM_INVALID, "INT8 dense metadata requires max_seqlen or seqused on each side");
        }
        CHECK_COND(batchSize > 0 && batchSize < INT32_MAX, ACLNN_ERR_PARAM_INVALID,
                   "INT8 metadata requires a positive INT32 batch size");
    }
    CHECK_COND(metadata != nullptr && metadata->GetDataType() == op::DataType::DT_INT32 &&
                   (paged || metadata->GetStorageFormat() == ge::FORMAT_ND) && op::IsContiguous(metadata) &&
                   metadata->GetViewShape().GetDimNum() == METADATA_RANK &&
                   metadata->GetViewShape().GetDim(0) == METADATA_ROWS && metadata->GetViewShape().GetDim(1) > 0,
               ACLNN_ERR_PARAM_INVALID, "INT8 metadata requires a contiguous INT32 buffer with shape (2, L)");
    if (paged) {
        CHECK_COND(metadata->GetViewShape().GetDim(1) >= PAGED_METADATA_WORDS, ACLNN_ERR_PARAM_INVALID,
                   "Paged INT8 metadata requires at least %u words per row", PAGED_METADATA_WORDS);
        auto ret = CheckExistency(maxSeqlenQ, maxSeqlenKv, layoutQ, layoutKv, cuSeqlensQOptional, cuSeqlensKvOptional,
                                  sequsedQOptional, sequsedKvOptional, metadata);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }
    for (const auto* lengths : {cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional, sequsedKvOptional}) {
        CHECK_COND(!IsTensorExist(lengths) ||
                       (lengths->GetDataType() == op::DataType::DT_INT32 &&
                        (paged || (lengths->GetStorageFormat() == ge::FORMAT_ND && op::IsContiguous(lengths)))),
                   ACLNN_ERR_PARAM_INVALID,
                   "INT8 length tensors must be INT32 and contiguous ND for non-paged layouts");
    }
    return CheckConsistency(batchSize, numHeadsQ, numHeadsKv, cuSeqlensQOptional, cuSeqlensKvOptional, sequsedQOptional,
                            sequsedKvOptional);
}

inline bool QuantFlashAttnMetadataCheck::IsTensorExist(const aclTensor* tensor)
{
    return (tensor != nullptr) && (tensor->GetViewShape().GetDimNum() > 0) && (tensor->GetViewShape().GetDim(0) > 0) &&
           (tensor->GetData() != nullptr);
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckBaseAttr(int64_t batchSize, int64_t maxSeqlenQ,
                                                              int64_t maxSeqlenKv, int64_t numHeadsQ,
                                                              int64_t numHeadsKv, int64_t headDim, int64_t headDimV,
                                                              int64_t quantMode, const char* layoutQ,
                                                              const char* layoutQDescale, const char* layoutKv,
                                                              const char* layoutOut, bool isGradEnabled)
{
    // layout 为必选属性字符串, 判空需先于任何字符串构造/集合查询, 避免 std::string 构造 nullptr 抛出未捕获异常
    CHECK_COND(layoutQ != nullptr, ACLNN_ERR_PARAM_NULLPTR, "layoutQ must not be null");
    CHECK_COND(layoutQDescale != nullptr, ACLNN_ERR_PARAM_NULLPTR, "layoutQDescale must not be null");
    CHECK_COND(layoutKv != nullptr, ACLNN_ERR_PARAM_NULLPTR, "layoutKv must not be null");
    CHECK_COND(layoutOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "layoutOut must not be null");

    CHECK_COND((batchSize == -1 || batchSize > 0), ACLNN_ERR_PARAM_INVALID,
               "batchSize must be -1 or greater than 0, but got %ld", batchSize);

    constexpr int64_t A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32 = 0;
    constexpr int64_t A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 = 6;
    constexpr int64_t A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16 = 7;
    constexpr int64_t A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16 = 10;
    static const std::unordered_set<int64_t> quantModeSet = {
        A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32, A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32,
        A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32,
        A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16, A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16};
    CHECK_COND(quantModeSet.count(quantMode) > 0, ACLNN_ERR_PARAM_INVALID,
               "quantMode only supports 0 (A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32), "
               "1 (A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) "
               "6 (A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) "
               "7 (A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16) "
               "and 10 (A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16) "
               "but got %ld",
               quantMode);

    // 文档约束(单参数校验): max_seqlen_q / max_seqlen_kv 值域为 -1(默认,表示未传) 或 >=0(有效值)
    // 场景相关的存在性约束由 CheckExistency(特性交叉校验)负责: 非TND时与seqused_q/kv至少传1个
    CHECK_COND((maxSeqlenQ == -1 || maxSeqlenQ >= 0), ACLNN_ERR_PARAM_INVALID,
               "maxSeqlenQ must be -1 or greater than 0, but got %ld", maxSeqlenQ);
    CHECK_COND((maxSeqlenKv == -1 || maxSeqlenKv >= 0), ACLNN_ERR_PARAM_INVALID,
               "maxSeqlenKv must be -1 or greater than 0, but got %ld", maxSeqlenKv);

    CHECK_COND(numHeadsQ > 0, ACLNN_ERR_PARAM_INVALID, "numHeadsQ must be greater than 0, but got %ld", numHeadsQ);
    CHECK_COND(numHeadsKv > 0, ACLNN_ERR_PARAM_INVALID, "numHeadsKv must be greater than 0, but got %ld", numHeadsKv);

    constexpr int64_t HEAD_DIM_64 = 64;
    constexpr int64_t HEAD_DIM_72 = 72;
    constexpr int64_t HEAD_DIM_128 = 128;
    constexpr int64_t HEAD_DIM_192 = 192;
    constexpr int64_t HEAD_DIM_256 = 256;
    constexpr int64_t HEAD_DIM_512 = 512;
    static const std::unordered_set<int64_t> headDimSet = {HEAD_DIM_64,  HEAD_DIM_72,  HEAD_DIM_128,
                                                           HEAD_DIM_192, HEAD_DIM_256, HEAD_DIM_512};
    CHECK_COND(headDimSet.count(headDim) > 0, ACLNN_ERR_PARAM_INVALID,
               "headDim only supports %ld, %ld, %ld, %ld, %ld, %ld, but got %ld", HEAD_DIM_64, HEAD_DIM_72,
               HEAD_DIM_128, HEAD_DIM_192, HEAD_DIM_256, HEAD_DIM_512, headDim);

    // 校验 headDimV: 仅 (headDim=192, headDimV=128) 允许异值, 其余仍要求 headDimV == headDim
    CHECK_COND((headDim == HEAD_DIM_192 && headDimV == 128) || headDimV == headDim, ACLNN_ERR_PARAM_INVALID,
               "headDimV must be equal to headDim, or be 128 when headDim is 192; got headDimV=%ld, headDim=%ld",
               headDimV, headDim);

    static const std::unordered_set<std::string> layoutQSet = {"BSND", "TND", "BNSD", "NTD"};
    CHECK_COND(layoutQSet.count(layoutQ) > 0, ACLNN_ERR_PARAM_INVALID,
               "layoutQ only supports BSND, TND, BNSD, NTD, but got %s", layoutQ);

    static const std::unordered_set<std::string> layoutQDescaleSet = {"BSND", "TND", "BNSD", "N2TGD", "NT", "BN2SGD"};
    CHECK_COND(layoutQDescaleSet.count(layoutQDescale) > 0, ACLNN_ERR_PARAM_INVALID,
               "layoutQDescale only supports BSND, TND, BNSD, N2TGD, NT, BN2SGD, but got %s", layoutQDescale);

    // 仅 arch35 MxFP8 的 layout_q=TND 时支持 headDim=512
    if (headDim == HEAD_DIM_512) {
        const auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
        CHECK_COND(npuArch == NpuArch::DAV_3510, ACLNN_ERR_PARAM_INVALID,
                   "D=512 requires arch35 (DAV_3510), got NPU arch %u", static_cast<uint32_t>(npuArch));
        CHECK_COND(quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32, ACLNN_ERR_PARAM_INVALID,
                   "D=512 requires MxFP8 quant mode, got %ld", quantMode);
        CHECK_COND(strcmp(layoutQ, "TND") == 0 && strcmp(layoutOut, "TND") == 0, ACLNN_ERR_PARAM_INVALID,
                   "MxFP8 D=512 requires TND query and output layouts, got %s and %s", layoutQ, layoutOut);
        CHECK_COND(strcmp(layoutKv, "TND") == 0 || strcmp(layoutKv, "PA_BBND") == 0 ||
                       strcmp(layoutKv, "PA_BNBD") == 0 || strcmp(layoutKv, "PA_NZ") == 0,
                   ACLNN_ERR_PARAM_INVALID, "MxFP8 D=512 requires TND, PA_BBND, PA_BNBD or PA_NZ KV, got %s", layoutKv);
    }

    // 一致性校验: MxFP8 场景下 layout_q_descale 与 layout_q 必须一一匹配, 否则 kernel 会按错误排布解析 scale
    if (quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32) {
        if (strcmp(layoutQDescale, "TND") == 0 || strcmp(layoutQDescale, "N2TGD") == 0) {
            CHECK_COND(strcmp(layoutQ, "TND") == 0, ACLNN_ERR_PARAM_INVALID,
                       "When quantMode is %ld (MxFP8) and layoutQDescale is %s, layoutQ must be TND, but got %s",
                       quantMode, layoutQDescale, layoutQ);
        } else if (strcmp(layoutQDescale, "BNSD") == 0) {
            CHECK_COND(strcmp(layoutQ, "BNSD") == 0, ACLNN_ERR_PARAM_INVALID,
                       "When quantMode is %ld (MxFP8) and layoutQDescale is %s, layoutQ must be BNSD, but got %s",
                       quantMode, layoutQDescale, layoutQ);
        } else if (strcmp(layoutQDescale, "BSND") == 0 || strcmp(layoutQDescale, "BN2SGD") == 0) {
            CHECK_COND(strcmp(layoutQ, "BSND") == 0, ACLNN_ERR_PARAM_INVALID,
                       "When quantMode is %ld (MxFP8) and layoutQDescale is %s, layoutQ must be BSND, but got %s",
                       quantMode, layoutQDescale, layoutQ);
        } else {
            CHECK_COND(strcmp(layoutQDescale, "NT") != 0, ACLNN_ERR_PARAM_INVALID,
                       "When quantMode is %ld (MxFP8), layoutQDescale %s is not supported", quantMode, layoutQDescale);
        }
    }

    static const std::unordered_set<std::string> layoutKvSet = {"BSND", "TND", "BNSD", "PA_BNBD", "PA_BBND", "PA_NZ"};
    CHECK_COND(layoutKvSet.count(layoutKv) > 0, ACLNN_ERR_PARAM_INVALID,
               "layoutKv only supports BSND, TND, BNSD, PA_BNBD, PA_BBND, PA_NZ, but got %s", layoutKv);

    static const std::unordered_set<std::string> layoutOutSet = {"BSND", "TND", "BNSD"};
    CHECK_COND(layoutOutSet.count(layoutOut) > 0, ACLNN_ERR_PARAM_INVALID,
               "layoutOut only supports BSND, TND, BNSD, but got %s", layoutOut);

    // 一致性校验: MxFP8 (quantMode=1) 场景下 layout_out 支持 TND/BNSD/BSND
    CHECK_COND(!(quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 && strcmp(layoutOut, "TND") != 0 &&
                 strcmp(layoutOut, "BNSD") != 0 && strcmp(layoutOut, "BSND") != 0),
               ACLNN_ERR_PARAM_INVALID,
               "When quantMode is %ld (MxFP8), layoutOut only supports TND, BNSD and BSND, but got %s", quantMode,
               layoutOut);

    // 一致性校验: MxFP8 (quantMode=1) 场景下 layout_q 支持 TND/BNSD/BSND
    CHECK_COND(!(quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 && strcmp(layoutQ, "TND") != 0 &&
                 strcmp(layoutQ, "BNSD") != 0 && strcmp(layoutQ, "BSND") != 0),
               ACLNN_ERR_PARAM_INVALID,
               "When quantMode is %ld (MxFP8), layoutQ only supports TND, BNSD and BSND, but got %s", quantMode,
               layoutQ);

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckMask(int64_t maskMode, int64_t winLeft, int64_t winRight,
                                                          int64_t quantMode, bool isGradEnabled)
{
    constexpr int64_t NO_MASK = 0;
    constexpr int64_t CAUSAL_MASK = 3;
    constexpr int64_t SLIDING_WINDOW = 4;

    static const std::unordered_set<int64_t> maskSet = {NO_MASK, CAUSAL_MASK, SLIDING_WINDOW};
    CHECK_COND(maskSet.count(maskMode) > 0, ACLNN_ERR_PARAM_INVALID,
               "maskMode only supports %ld, %ld, %ld, but got %ld", NO_MASK, CAUSAL_MASK, SLIDING_WINDOW, maskMode);
    CHECK_COND(winLeft >= -1 && winLeft <= INT32_MAX, ACLNN_ERR_PARAM_INVALID,
               "winLeft must be in [-1, INT32_MAX], but got %ld", winLeft);
    CHECK_COND(winRight >= -1 && winRight <= INT32_MAX, ACLNN_ERR_PARAM_INVALID,
               "winRight must be in [-1, INT32_MAX], but got %ld", winRight);

    // 非maskMode = 4 (SLIDING_WINDOW) 场景下 winLeft 和 winRight 必须为 -1
    if (maskMode != SLIDING_WINDOW) {
        CHECK_COND(winLeft == -1 && winRight == -1, ACLNN_ERR_PARAM_INVALID,
                   "When maskMode is not 4 (SLIDING_WINDOW), winLeft and winRight must be -1, "
                   "but got winLeft=%ld, winRight=%ld",
                   winLeft, winRight);
    } else if (!isGradEnabled) {
        CHECK_COND(quantMode == A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32, ACLNN_ERR_PARAM_INVALID,
                   "Forward maskMode 4 requires MXFP8 (quantMode 1), but got %ld", quantMode);
        CHECK_COND(op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510, ACLNN_ERR_PARAM_INVALID,
                   "Forward MXFP8 maskMode 4 is only supported on DAV_3510");
    }

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckExistency(
    int64_t maxSeqlenQ, int64_t maxSeqlenKv, const char* layoutQ, const char* layoutKv,
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, const aclTensor* metadata)
{
    CHECK_COND(metadata != nullptr, ACLNN_ERR_PARAM_NULLPTR, "metadata should be provided, but got null");

    if (strcmp(layoutQ, "TND") == 0 || strcmp(layoutQ, "NTD") == 0) {
        // 文档约束: layout_q为TND或NTD时, cu_seqlens_q必须传入, seqused_q与max_seqlen_q可选
        CHECK_COND(IsTensorExist(cuSeqlensQOptional), ACLNN_ERR_PARAM_INVALID,
                   "When layoutQ is TND or NTD, cuSeqlensQOptional should be provided, but got null");
    } else {
        // 文档约束: layout_q不为TND/NTD时, cu_seqlens_q不支持传入
        CHECK_COND(!IsTensorExist(cuSeqlensQOptional), ACLNN_ERR_PARAM_INVALID,
                   "When layoutQ is not TND or NTD, cuSeqlensQOptional should not be provided, but got non-null");
        // 文档约束: layout_q不为TND/NTD时, seqused_q与max_seqlen_q至少传入其中一个 (-1表示max_seqlen_q未传)
        CHECK_COND(((maxSeqlenQ >= 0) || IsTensorExist(sequsedQOptional)), ACLNN_ERR_PARAM_INVALID,
                   "When layoutQ is not TND or NTD, at least one of maxSeqlenQ or sequsedQOptional must be provided");
    }

    if (strcmp(layoutKv, "TND") == 0) {
        // 文档约束: layout_kv为TND时, cu_seqlens_kv必须传入, seqused_kv与max_seqlen_kv可选
        CHECK_COND(IsTensorExist(cuSeqlensKvOptional), ACLNN_ERR_PARAM_INVALID,
                   "When layoutKv is TND, cuSeqlensKvOptional should be provided, but got null");
    } else {
        // 文档约束: layout_kv不为TND时, cu_seqlens_kv不支持传入
        CHECK_COND(!IsTensorExist(cuSeqlensKvOptional), ACLNN_ERR_PARAM_INVALID,
                   "When layoutKv is not TND, cuSeqlensKvOptional should not be provided, but got non-null");

        // 判断是否为PA场景 (PA_BBND/PA_BNBD/PA_NZ)
        bool isPaLayout =
            (strcmp(layoutKv, "PA_BBND") == 0 || strcmp(layoutKv, "PA_BNBD") == 0 || strcmp(layoutKv, "PA_NZ") == 0);
        if (isPaLayout) {
            // 文档约束: layout_kv为PA场景时, seqused_kv必须传入
            CHECK_COND(IsTensorExist(sequsedKvOptional), ACLNN_ERR_PARAM_INVALID,
                       "When layoutKv is PA (PA_BBND/PA_BNBD/PA_NZ), sequsedKv must be provided, but got null");
        } else {
            // 文档约束: layout_kv不为TND且不为PA场景时, seqused_kv与max_seqlen_kv至少传入其中一个
            // (-1表示max_seqlen_kv未传)
            CHECK_COND(((maxSeqlenKv >= 0) || IsTensorExist(sequsedKvOptional)), ACLNN_ERR_PARAM_INVALID,
                       "When layoutKv is not TND and not PA, at least one of maxSeqlenKv or "
                       "sequsedKv must be provided");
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
    CHECK_COND(CheckSeqLens(isCu, batchSize, cuSeqlensQOptional) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "cuSeqlensQOptional is not valid!");
    CHECK_COND(CheckSeqLens(isCu, batchSize, cuSeqlensKvOptional) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "cuSeqlensKvOptional is not valid!");
    CHECK_COND(CheckSeqLens(!isCu, batchSize, sequsedQOptional) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "sequsedQOptional is not valid!");
    CHECK_COND(CheckSeqLens(!isCu, batchSize, sequsedKvOptional) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "sequsedKvOptional is not valid!");

    CHECK_COND((numHeadsQ % numHeadsKv == 0), ACLNN_ERR_PARAM_INVALID,
               "numHeadsQ must be divisible by numHeadsKv, but got numHeadsQ=%ld, numHeadsKv=%ld", numHeadsQ,
               numHeadsKv);

    return ACLNN_SUCCESS;
}

inline aclnnStatus QuantFlashAttnMetadataCheck::CheckSeqLens(bool isCu, int64_t batchSize, const aclTensor* seqLens)
{
    if (seqLens == nullptr) {
        return ACLNN_SUCCESS;
    }

    CHECK_COND(seqLens->GetViewShape().GetDimNum() == 1, ACLNN_ERR_PARAM_INVALID,
               "seqLens must be 1D tensor, but got %ld dims", seqLens->GetViewShape().GetDimNum());

    if (isCu) {
        CHECK_COND(seqLens->GetViewShape().GetDim(0) == batchSize + 1, ACLNN_ERR_PARAM_INVALID,
                   "cuSeqLens shape must be (batchSize+1,), but got %ld", seqLens->GetViewShape().GetDim(0));
    } else {
        CHECK_COND(seqLens->GetViewShape().GetDim(0) == batchSize, ACLNN_ERR_PARAM_INVALID,
                   "seqLens shape must be (batchSize,), but got %ld", seqLens->GetViewShape().GetDim(0));
    }

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
