/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file incre_flash_attention_tiling_check.cpp
 * \brief
 */

#include <numeric>
#include "incre_flash_attention_tiling_impl.h"
#include "incre_flash_attention_tiling_base.h"
#include "log/log.h"

namespace optiling {

custom::graphStatus IFATiling::CheckPABlockSize() const
{
    OP_CHECK_IF(blockSize_ == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "block_size", std::to_string(blockSize_),
                                                      "Must be nonzero when Page Attention is enabled"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(blockSize_ > MAX_BLOCK_SIZE,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "block_size", std::to_string(blockSize_),
                                                      "Must be at most " + std::to_string(MAX_BLOCK_SIZE)),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(((inputKvType_ == at::ScalarType::Char) && (blockSize_ % 32 != 0)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "block_size", std::to_string(blockSize_),
                                                      "Must be 32 aligned when KV cache dtype is int8"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(((inputKvType_ == at::ScalarType::Half) || (inputKvType_ == at::ScalarType::BFloat16)) &&
                    (blockSize_ % 16 != 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "block_size", std::to_string(blockSize_),
                                                      "Must be 16 aligned when KV cache dtype is float16 or bfloat16"),
                return custom::graphStatus::GRAPH_FAILED);
    return custom::graphStatus::GRAPH_SUCCESS;
}

bool IFATiling::IsZeroDimTensor(const at::IntArrayRef& shape) const
{
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) {
            return true;
        }
    }
    return false;
}

std::string IFATiling::GetTensorDimString(const at::IntArrayRef& shape) const
{
    std::stringstream ss;
    ss << "[";
    bool isFirst = true;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (!isFirst) {
            ss << ", ";
        }
        ss << std::to_string(shape[i]);
        isFirst = false;
    }
    ss << "]";
    return ss.str();
}

bool IFATiling::CheckIfRollBack() const
{
    if (sMax_ == 0U) {
        return false; // 空tensor由新模板处理
    }

    if (socVersion_ != IfaSocVersion::SOC_ASCEND_310P) {
        // 1 page attention
        if (ifaContext_->blockTable.hasValue) {
            return false;
        }
    }

    // 4 D>=1024
    if (headDim_ >= 1024U) {
        return true;
    }

    if (CanChangeToNew()) {
        return false;
    }

    return true;
}

bool IFATiling::ShapeEqual(const at::IntArrayRef& aShape, const at::IntArrayRef& bShape) const
{
    if (aShape.size() != bShape.size()) {
        return false;
    }

    for (size_t idx = 0; idx < aShape.size(); idx++) {
        if (aShape[idx] != bShape[idx]) {
            return false;
        }
    }

    return true;
}

bool IFATiling::CanChangeToNew() const
{
    if (inOutMode_ == TilingInOutMode::BF16_BF16) {
        return true;
    }
    if (inOutMode_ == TilingInOutMode::BF16_INT8) {
        return true;
    }

    if (inOutMode_ == TilingInOutMode::FP16_FP16 || inOutMode_ == TilingInOutMode::FP16_INT8) {
        return true;
    }

    if (inOutMode_ == TilingInOutMode::INT8_BF16 || inOutMode_ == TilingInOutMode::INT8_FP16) {
        return true;
    }
    return false;
}

custom::graphStatus IFATiling::CheckSupportKVLeftPadding()
{
    OP_CHECK_IF(
        ropeFlag_,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "kv_padding_size", "Not supported in MLA"),
        return custom::graphStatus::GRAPH_FAILED);
    if (!batchContinuousFlag_ || !actualSeqLenFlag_ || pageAttentionFlag_) {
        OP_LOGD(ifaContext_->opName, "KVLeftPadding illegal condition:  \
      pagedAttention scene: %d, not isBatchContinues: %d, actualSeqLen not exist: %d.",
                pageAttentionFlag_, !batchContinuousFlag_, !actualSeqLenFlag_);
        return custom::graphStatus::GRAPH_SUCCESS;
    }
    kvPaddingSizeFlag_ = true;
    OP_LOGD(ifaContext_->opName, "KVLeftPadding starts to be used.");
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::SharedPrefixCheckBasic()
{
    OP_CHECK_IF(
        !ifaContext_->keySharedPrefix.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix", "Tensor is required"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        !ifaContext_->keySharedPrefix.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix", "Descriptor is required"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        !ifaContext_->valueSharedPrefix.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "value_shared_prefix", "Tensor is required"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        !ifaContext_->valueSharedPrefix.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "value_shared_prefix", "Descriptor is required"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->keySharedPrefix.dType != inputKvType_,
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "key_shared_prefix",
                                          DataTypeToSerialString(ifaContext_->keySharedPrefix.dType),
                                          DataTypeToSerialString(inputKvType_)),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->valueSharedPrefix.dType != inputKvType_,
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "value_shared_prefix",
                                          DataTypeToSerialString(ifaContext_->valueSharedPrefix.dType),
                                          DataTypeToSerialString(inputKvType_)),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(pageAttentionFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix, value_shared_prefix",
                                                         "Shared prefix with page attention is not supported"),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(kvPaddingSizeFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix, value_shared_prefix",
                                                         "Shared prefix with KV padding is not supported"),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(socVersion_ == IfaSocVersion::SOC_ASCEND_310P,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix, value_shared_prefix",
                                                         "Shared prefix is not supported on Ascend 310P"),
                return custom::graphStatus::GRAPH_FAILED);

    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::SharedPrefixCheckShapes(const at::IntArrayRef& keyShape,
                                                       const at::IntArrayRef& valueShape) const
{
    OP_CHECK_IF(!ShapeEqual(keyShape, valueShape),
                OP_LOGE_FOR_INVALID_SHAPE(ifaContext_->opName, "key_shared_prefix", GetTensorDimString(keyShape),
                                          GetTensorDimString(valueShape)),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(keyShape.size() != ifaContext_->query.shape.size(),
                OP_LOGE_FOR_INVALID_SHAPEDIM(ifaContext_->opName, "key_shared_prefix", std::to_string(keyShape.size()),
                                             std::to_string(ifaContext_->query.shape.size())),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(keyShape[0] != 1,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                      GetTensorDimString(keyShape), "The batch dimension must be 1"),
                return custom::graphStatus::GRAPH_FAILED);

    if (inputLayout_ == IfaLayout::BSH_BSND) {
        OP_CHECK_IF(keyShape.size() == 3 && keyShape[2] != numKvHeads_ * headDim_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        ifaContext_->opName, "key_shared_prefix", GetTensorDimString(keyShape),
                        "The H dimension must equal " + std::to_string(numKvHeads_ * headDim_)),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(keyShape.size() == 4 && keyShape[2] != numKvHeads_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                          GetTensorDimString(keyShape),
                                                          "The N dimension must equal " + std::to_string(numKvHeads_)),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(keyShape.size() == 4 && keyShape[3] != headDim_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                          GetTensorDimString(keyShape),
                                                          "The D dimension must equal " + std::to_string(headDim_)),
                    return custom::graphStatus::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(keyShape[1] != numKvHeads_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                          GetTensorDimString(keyShape),
                                                          "The N dimension must equal " + std::to_string(numKvHeads_)),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(keyShape[3] != headDim_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                          GetTensorDimString(keyShape),
                                                          "The D dimension must equal " + std::to_string(headDim_)),
                    return custom::graphStatus::GRAPH_FAILED);
    }

    return custom::graphStatus::GRAPH_SUCCESS;
}

bool IFATiling::CheckUbSpace()
{
    if (!CalcUbBmm()
        // || !CalcUbSoftMax()
        || !CalcUbAttenMask()) {
        return false;
    }
    return true;
}

bool IFATiling::IsFlashDecode(uint32_t coreNum, IfaPerfMode perfMode)
{
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        perfMode = IfaPerfMode::BMM_ALL_BY_VEC;
        if (nNumOfQInOneGroup_ * qSeqSize_ > 1U) {
            OP_LOGD(ifaContext_->opName, "flash decode has not been implemented when 310P and GQA > 1.");
            return false;
        }
    }

    if (pageAttentionFlag_ && socVersion_ == IfaSocVersion::SOC_ASCEND_910B &&
        perfMode != IfaPerfMode::CUBE_VIEW_MM_MLA && maxActualseq_ <= 1024U) { // 1024, 经验值
        return false;
    }
    constexpr uint32_t maxQNum = 128U;
    if (ropeFlag_ && (qSeqSize_ > 1U || nNumOfQInOneGroup_ > maxQNum)) {
        return false; // 投机推理 和 G > 64 切G待实现
    }

    if (gqaMtpFlag_) {
        return false; // 投机推理FD待实现
    }

    if (CheckCoreOkFlag(coreNum, perfMode)) {
        return true;
    }

    return false;
}

bool IFATiling::CheckCoreOkFlag(uint32_t coreNum, IfaPerfMode perfMode) const
{
    bool coreOkFlag = false;
    float flashDecodeBNRatio = static_cast<float>(0.4); // 0.4, 经验值
    if (perfMode == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD || perfMode == IfaPerfMode::CUBE_VIEW_MM ||
        perfMode == IfaPerfMode::CUBE_VIEW_MM_MLA || perfMode == IfaPerfMode::CUBE_VIEW_MM_DD) {
        flashDecodeBNRatio = 0.5; // 0.5, 经验值
        coreOkFlag = (static_cast<float>(batchSize_ * numKvHeads_) <= flashDecodeBNRatio * coreNum);
    } else if (perfMode == IfaPerfMode::BMM_ALL_BY_VEC) {
        flashDecodeBNRatio = 0.5; // 0.5, 全V模板可以按0.5切分
        coreOkFlag = (static_cast<float>(batchSize_ * numKvHeads_) < flashDecodeBNRatio * coreNum);
    } else {
        coreOkFlag = (static_cast<float>(batchSize_ * numKvHeads_) < flashDecodeBNRatio * coreNum);
    }

    if (coreOkFlag && (nNumOfQInOneGroup_ == 1U)) {
        OP_LOGD(ifaContext_->opName, "Flash Decode Split kv."); // 非gqa时这里只判断bn是否满足
        return true;
    }

    if (coreOkFlag && (maxActualseq_ >= 2048U)) { // 2048, 在flash decode + gqa时的经验值
        OP_LOGD(ifaContext_->opName, "Flash Decode And GQA Split kv.");
        return true;
    }
    return false;
}

bool IFATiling::EnableCubeViewMM() const
{
    if (!CheckConstraints()) {
        return false;
    }

    if (!CheckDataCopyNd2Nz()) {
        return false;
    }

    uint32_t s2Loop = (maxActualseq_ + 2048U - 1U) / 2048U;
    if (static_cast<uint64_t>(batchSize_) * numKvHeads_ * s2Loop <= 128U) { // 128: 性能收益临界值
        return false;
    }

    std::string layOutStr = ifaContext_->layOut;
    if (pageAttentionFlag_ && layOutStr == "BNSD") {
        bool quantFlag = antiQuantFlag_ && (antiquantMode_ == PER_CHANNEL_MODE) &&
                         (inputQType_ == at::ScalarType::Half || inputQType_ == at::ScalarType::BFloat16) &&
                         (inputKvType_ == at::ScalarType::Char);
        bool noQuantFlag = (inputQType_ == at::ScalarType::Half && inputKvType_ == at::ScalarType::Half) ||
                           (inputQType_ == at::ScalarType::BFloat16 && inputKvType_ == at::ScalarType::BFloat16);
        if (quantFlag || noQuantFlag) {
            return true;
        }
    }

    return false;
}

bool IFATiling::CheckDataCopyNd2Nz() const
{
    if (innerPrecise_ == IFA_HIGH_PRECISION) {
        return false;
    }
    std::string layOutStr = ifaContext_->layOut;
    if (layOutStr == "BSH" || layOutStr == "BSND") {
        // 拷贝KV时, DataCopy ND2NZ指令不支持行Stride大于等于65536
        if (static_cast<uint64_t>(headDim_) * numKvHeads_ >= 65536U) {
            return false;
        }
    }
    return true;
}

bool IFATiling::CheckConstraints() const
{
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 16U) { // 16: group size
        return false;
    }
    if (headDim_ != 128U) { // 128: D dim
        return false;
    }
    return true;
}

bool IFATiling::EnableCubeViewMMDD() const
{
    if (!CheckConstraints()) {
        return false;
    }
    if (innerPrecise_ == IFA_HIGH_PRECISION) {
        return false;
    }
    if (softmaxLseFlag_) {
        return false;
    }

    std::string layOutStr = ifaContext_->layOut;
    if (layOutStr == "BSH" || layOutStr == "BSND") {
        // 拷贝KV时, DataCopy ND2NZ指令不支持行Stride大于等于65536
        if (static_cast<uint64_t>(headDim_) * numKvHeads_ >= 65536U) {
            return false;
        }
    }
    if (layOutStr == "TND" || layOutStr == "TND_NTD") {
        return false;
    }
    if (ifaContext_->antiquantOffset.hasValue || ifaContext_->keyAntiquantOffset.hasValue ||
        ifaContext_->valueAntiquantOffset.hasValue) {
        return false;
    }
    if (gqaKvNZFlag_ && pageAttentionFlag_ && antiQuantFlag_ &&
        (antiquantMode_ == PER_CHANNEL_MODE || antiquantMode_ == PER_TOKEN_MODE) &&
        (inputQType_ == at::ScalarType::BFloat16) && (inputKvType_ == at::ScalarType::Char)) {
        return true;
    }
    return false;
}

bool IFATiling::DealSameSeqEachBatch() const
{
    if (!batchContinuousFlag_) {
        if (actualSeqLenFlag_) {
            return isSameActualseq_;
        } else {
            return isSameSeqAllKVTensor_;
        }
    } else {
        return isSameActualseq_;
    }
}

bool IFATiling::HasZeroSeqBatch() const
{
    if (!batchContinuousFlag_) {
        if (actualSeqLenFlag_) {
            return hasZeroActualseq_;
        } else {
            return hasZeroSeqKVTensor_;
        }
    } else {
        return hasZeroActualseq_;
    }
}

bool IFATiling::IsKvZeroBatchSplit(bool needUpdate, uint32_t lastValidBMoreIdx, uint32_t bSize,
                                   const std::vector<uint32_t>& s1OuterNum,
                                   const std::vector<uint32_t>& s2OuterNum) const
{
    if (needUpdate) {
        return false;
    }
    if ((lastValidBMoreIdx <= 0U) || (lastValidBMoreIdx >= bSize)) {
        return false;
    }
    if (s1OuterNum[lastValidBMoreIdx] == 0) {
        return false;
    }
    if (s2OuterNum[lastValidBMoreIdx] != 0) {
        return false;
    }
    return true;
}

bool IFATiling::EnableGQA310P()
{
    if (IsFlashDecode(aicNum_, IfaPerfMode::BMM_ALL_BY_VEC)) {
        return false;
    }
    if (nNumOfQInOneGroup_ * qSeqSize_ > 1U) {
        return true;
    }
    if (pageAttentionFlag_ && nNumOfQInOneGroup_ * qSeqSize_ == 1U && (seqSize_ >= 256U) &&
        inputLayout_ == IfaLayout::BSH_BSND) {
        return true;
    }
    if (!pageAttentionFlag_ && nNumOfQInOneGroup_ * qSeqSize_ == 1U && (seqSize_ >= 256U) &&
        inputLayout_ == IfaLayout::BNSD) {
        return true;
    }
    return false;
}

bool IFATiling::EnableCubeViewMMFullLoad()
{
    if (!CheckConstraints()) {
        return false;
    }
    if (IsFlashDecode(aicNum_, IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD)) {
        return false;
    }
    if (softmaxLseFlag_) {
        return false;
    }
    if (!CheckDataCopyNd2Nz()) {
        return false;
    }
    if (!DealSameSeqEachBatch()) {
        return false;
    }
    if (HasZeroSeqBatch()) {
        return false;
    }
    if (maxActualseq_ > 2048U || maxActualseq_ == 0U) {
        return false;
    }

    if (static_cast<uint64_t>(batchSize_) * numKvHeads_ <= 128U) { // 128: 性能收益临界值
        return false;
    }

    if (antiQuantFlag_) {
        return false;
    }
    return true;
}

bool IFATiling::EnableAllVec() const
{
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        return true;
    }
    if (pageAttentionFlag_) {
        return false;
    }
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 1U) {
        return false;
    }
    if (headDim_ > 512U) { // 全VEC模板仅支持headDim_不大于512
        return false;
    }
    return (inputQType_ == at::ScalarType::Half) && (inputKvType_ == at::ScalarType::Half) &&
           (outputType_ == at::ScalarType::Half);
}

bool IFATiling::EnableC1V1() const
{
    if (splitKVFlag_) {
        return false;
    }
    if (sysPrefixFlag_) {
        return false;
    }
    // 2:核数不超过vector总核数一半，可以按1:1启动cube和vector
    return (perfMode_ == IfaPerfMode::NORMAL) && (batchSize_ * numKvHeads_ * 2U <= aivNum_);
}

custom::graphStatus IFATiling::CheckPseShiftDataType() const
{
    auto pseShiftDataType = ifaContext_->pseShift.dType;
    if (pseShiftDataType != at::ScalarType::Half && pseShiftDataType != at::ScalarType::BFloat16) {
        OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "pse_shift", DataTypeToSerialString(pseShiftDataType),
                                  "float16 or bfloat16");
        return custom::graphStatus::GRAPH_FAILED;
    }

    switch (pseShiftDataType) {
        case at::ScalarType::Half:
        case at::ScalarType::BFloat16:
            OP_CHECK_IF(
                (inputQType_ != at::ScalarType::Char) && (inputQType_ != pseShiftDataType),
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "pse_shift", DataTypeToSerialString(pseShiftDataType),
                                          DataTypeToSerialString(inputQType_)),
                return custom::graphStatus::GRAPH_FAILED);
            break;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "pse_shift", DataTypeToSerialString(pseShiftDataType),
                                      "float16 or bfloat16");
            return custom::graphStatus::GRAPH_FAILED;
    }
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::ProcessPseShift()
{
    // get pse shift data
    if (!ifaContext_->pseShift.hasValue) {
        return custom::graphStatus::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(gqaKvNZFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "pse_shift",
                                                         "Not supported for IFA GQA with KV NZ"),
                return custom::graphStatus::GRAPH_FAILED);

    if (CheckPseShiftDataType() != custom::graphStatus::GRAPH_SUCCESS) {
        return custom::graphStatus::GRAPH_FAILED;
    }

    // check pse shift shape (B/1, N, 1, Si)
    at::IntArrayRef& pseShiftShape = ifaContext_->pseShift.shape;
    uint32_t pseShiftDimNum = pseShiftShape.size();
    OP_CHECK_IF(pseShiftDimNum != 4,
                OP_LOGE_FOR_INVALID_SHAPEDIM(ifaContext_->opName, "pse_shift", std::to_string(pseShiftDimNum), "4"),
                return custom::graphStatus::GRAPH_FAILED);
    pseShiftBatch_ = pseShiftShape[PSE_SHIFT_B];
    uint32_t pseShiftN = pseShiftShape[PSE_SHIFT_N];
    uint32_t pseShiftS0 = pseShiftShape[PSE_SHIFT_S0];
    pseShiftS1_ = pseShiftShape[PSE_SHIFT_S1];

    OP_CHECK_IF(
        (pseShiftBatch_ != 1 && pseShiftBatch_ != batchSize_) || (pseShiftN != numHeads_) || (pseShiftS0 != 1),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "pse_shift", GetTensorDimString(pseShiftShape),
                                              "Expected (B, N, 1, S) or (1, N, 1, S)"),
        return custom::graphStatus::GRAPH_FAILED);

    if (pseShiftS1_ < seqSize_) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "pse_shift", GetTensorDimString(pseShiftShape),
                                              "The S dimension must be at least " + std::to_string(seqSize_));
        return custom::graphStatus::GRAPH_FAILED;
    }

    pseShiftFlag_ = true;
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckTndMaskShapeWithSparseMode()
{
    auto maskShape = ifaContext_->attenMask; // input shape = 4
    if (sparseMode_ == 0U) {                 // sparse 0 模式只支持无mask
        OP_CHECK_IF(maskShape.hasValue,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "atten_mask",
                                                             "Must be absent for TND/TND_NTD when sparseMode is 0"),
                    return custom::graphStatus::GRAPH_FAILED);
        attenMaskFlag_ = false;
    } else if (sparseMode_ == 3U) { // sparse 3 模式需要attenMask
        OP_CHECK_IF(!maskShape.hasValue,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "atten_mask",
                                                             "Required for TND/TND_NTD when sparseMode is 3"),
                    return custom::graphStatus::GRAPH_FAILED);

        auto shape = ifaContext_->attenMask.shape;
        OP_CHECK_IF(
            shape.size() != 2U || shape[0] != 2048 || shape[1] != 2048, // 2， 只支持2维shape
            OP_LOGE_FOR_INVALID_SHAPE(ifaContext_->opName, "atten_mask", GetTensorDimString(shape), "[2048, 2048]"),
            return custom::graphStatus::GRAPH_FAILED);
        attenMaskFlag_ = true;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                              "For TND/TND_NTD only 0 or 3 is supported");
        return custom::graphStatus::GRAPH_FAILED;
    }
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckMaskShapeWithQSeq() const
{
    if (antiQuantFlag_ || (ifaContext_->dequantScaleQuery.hasValue && ropeFlag_)) {
        OP_CHECK_IF((ropeFlag_ && qSeqSize_ > 1U && static_cast<int32_t>(sparseMode_) != 3),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                        "Only 3 is supported when queryS > 1 with MLA antiquant or full quant"),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF((ropeFlag_ && qSeqSize_ == 1U && static_cast<int32_t>(sparseMode_) != 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                        "Only 0 is supported when queryS = 1 with MLA antiquant or full quant"),
                    return custom::graphStatus::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(
            (ropeFlag_ && qSeqSize_ > 1U &&
             (static_cast<int32_t>(sparseMode_) != 3 &&
              static_cast<int32_t>(sparseMode_) != 4)), // 3 : rightDown, 4 : band
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                                  "Only 3 or 4 is supported when queryS > 1 with unquantized MLA"),
            return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(
            (ropeFlag_ && qSeqSize_ == 1U &&
             (static_cast<int32_t>(sparseMode_) != 0 && static_cast<int32_t>(sparseMode_) != 4)),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                                  "Only 0 or 4 is supported when queryS = 1 with unquantized MLA"),
            return custom::graphStatus::GRAPH_FAILED);
    }
    OP_CHECK_IF(
        (ropeFlag_ && (qSeqSize_ > 1U || static_cast<int32_t>(sparseMode_) == 4) && !ifaContext_->attenMask.hasValue),
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            ifaContext_->opName, "atten_mask", "Required when queryS > 1 and sparseMode = 3, or sparseMode = 4 in MLA"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        (ropeFlag_ && qSeqSize_ == 1U && ifaContext_->attenMask.hasValue && static_cast<int32_t>(sparseMode_) != 4),
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "atten_mask",
                                                 "Must be absent when queryS = 1 and sparseMode is not 4 in MLA"),
        return custom::graphStatus::GRAPH_FAILED);
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckAttenMaskShape()
{
    auto maskShape = ifaContext_->attenMask; // input shape = 4
    if (!maskShape.hasValue) {
        attenMaskFlag_ = false;
        return custom::graphStatus::GRAPH_SUCCESS;
    }

    if (maskShape.GetShapeSize() == 0) {
        attenMaskFlag_ = false;
        OP_LOGW(ifaContext_->opName, "atten_mask tensor exist, but atten_mask shape size is 0.");
        return custom::graphStatus::GRAPH_SUCCESS;
    }
    return custom::graphStatus::GRAPH_FAILED;
}

custom::graphStatus IFATiling::ProcessAttenMask()
{
    // 与pfa保持一致，先判断sparsemode
    sparseMode_ = ifaContext_->sparseMode;

    if (inputLayout_ == IfaLayout::TND) {
        return CheckTndMaskShapeWithSparseMode();
    }

    if (CheckMaskShapeWithQSeq() != custom::graphStatus::GRAPH_SUCCESS) {
        return custom::graphStatus::GRAPH_FAILED;
    }

    if (CheckAttenMaskShape() == custom::graphStatus::GRAPH_SUCCESS) {
        return custom::graphStatus::GRAPH_SUCCESS;
    }

    at::ScalarType attenMaskType = ifaContext_->attenMask.dType;
    if (attenMaskType != at::ScalarType::Bool && attenMaskType != at::ScalarType::Char &&
        attenMaskType != at::ScalarType::Byte) {
        OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "atten_mask", DataTypeToSerialString(attenMaskType),
                                  "bool, int8 or uint8");
        return custom::graphStatus::GRAPH_FAILED;
    }

    if ((sparseMode_ == 3 || sparseMode_ == 4 || gqaMtpFlag_) &&
        (socVersion_ != IfaSocVersion::SOC_ASCEND_310P)) { // 3 : rightDown, 4 : band
        auto shape = ifaContext_->attenMask.shape;
        OP_CHECK_IF(
            (sparseMode_ != 0 && sparseMode_ != 1) &&
                (shape.size() != 2U || shape[0] != 2048 || shape[1] != 2048), // 2， 只支持2维shape
            OP_LOGE_FOR_INVALID_SHAPE(ifaContext_->opName, "atten_mask", GetTensorDimString(shape), "[2048, 2048]"),
            return custom::graphStatus::GRAPH_FAILED);

        attenMaskFlag_ = true;
        return custom::graphStatus::GRAPH_SUCCESS;
    }

    auto maskShape = ifaContext_->attenMask.shape; // input shape = 4
    uint32_t batchSizeOfMask = static_cast<uint32_t>(maskShape[0]);
    if (batchSizeOfMask != batchSize_) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "atten_mask", GetTensorDimString(maskShape),
                                              "Batch size must equal " + std::to_string(batchSize_));
        return custom::graphStatus::GRAPH_FAILED;
    }

    auto dimNumOfMask = maskShape.size();
    attenMaskSize_ = static_cast<uint32_t>(maskShape[dimNumOfMask - 1]);
    uint32_t minAttenMaskSize = pageAttentionFlag_ ? sMax_ : maxActualseq_;
    if (attenMaskSize_ < minAttenMaskSize) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "atten_mask", GetTensorDimString(maskShape),
                                              "S dimension must be at least " + std::to_string(minAttenMaskSize));
        return custom::graphStatus::GRAPH_FAILED;
    }

    attenMaskFlag_ = true;
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckDefaultMisc(std::string scene) const
{
    OP_CHECK_IF(pseShiftFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "pse_shift", "Not supported in " + scene),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(!batchContinuousFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key, value",
                                                         "KV cache must be continuous in " + scene),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(sysPrefixFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix, value_shared_prefix",
                                                         "Shared prefix is not supported in " + scene),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(outputType_ == at::ScalarType::Char,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "output",
                                                         "PostQuant is not supported in " + scene),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(
        kvPaddingSizeFlag_,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "kv_padding_size", "Not supported in " + scene),
        return custom::graphStatus::GRAPH_FAILED);

    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaTensor() const
{
    if (CheckGqaIOTensor() != custom::graphStatus::GRAPH_SUCCESS ||
        CheckGqaAntiquantTensor() != custom::graphStatus::GRAPH_SUCCESS ||
        CheckGqaBlockTable() != custom::graphStatus::GRAPH_SUCCESS) {
        return custom::graphStatus::GRAPH_FAILED;
    }

    // other tensors should be empty
    return CheckGqaTensorEmpty();
}

custom::graphStatus IFATiling::CheckGqaIOTensor() const
{
    if (!antiQuantFlag_) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            ifaContext_->opName, "query, key",
            DataTypeToSerialString(inputQType_) + ", " + DataTypeToSerialString(inputKvType_),
            "IFA GQA with KV NZ only supports antiquant, requiring different query and KV dtypes and int8 KV");
        return custom::graphStatus::GRAPH_FAILED;
    }
    OP_CHECK_IF(ifaContext_->query.dType != at::ScalarType::BFloat16,
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "query",
                                          DataTypeToSerialString(ifaContext_->query.dType), "bfloat16"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->key.dType != at::ScalarType::Char,
        OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "key", DataTypeToSerialString(ifaContext_->key.dType), "int8"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->value.dType != at::ScalarType::Char,
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "value",
                                          DataTypeToSerialString(ifaContext_->value.dType), "int8"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->attenOut.dType != at::ScalarType::BFloat16,
                OP_LOGE_FOR_INVALID_DTYPE(ifaContext_->opName, "attention output",
                                          DataTypeToSerialString(ifaContext_->attenOut.dType), "bfloat16"),
                return custom::graphStatus::GRAPH_FAILED);
    constexpr uint32_t kvNzDimNum = 5U;
    if (ifaContext_->key.shape.size() == kvNzDimNum) { // NZ
        std::string kShapeStr = GetTensorDimString(ifaContext_->key.shape);
        std::string vShapeStr = GetTensorDimString(ifaContext_->value.shape);
        OP_CHECK_IF(IsZeroDimTensor(ifaContext_->key.shape),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key", kShapeStr,
                                                          "Dimensions must be nonzero in GQA with KV NZ"),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(IsZeroDimTensor(ifaContext_->value.shape),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "value", vShapeStr,
                                                          "Dimensions must be nonzero in GQA with KV NZ"),
                    return custom::graphStatus::GRAPH_FAILED);
        uint32_t expected3rdDim = headDim_ / 32U;
        uint32_t expected5thDim = 32U; // 32U / sizeof(int8)
        bool isK3rdDimValid = expected3rdDim == ifaContext_->key.shape[2];
        bool isK5thDimValid = expected5thDim == ifaContext_->key.shape[4];
        OP_CHECK_IF(!isK3rdDimValid || !isK5thDimValid,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "key", kShapeStr,
                                                          "The third and fifth dimensions must be " +
                                                              std::to_string(expected3rdDim) + " and " +
                                                              std::to_string(expected5thDim)),
                    return custom::graphStatus::GRAPH_FAILED);
        bool isV3rdDimValid = expected3rdDim == ifaContext_->value.shape[2];
        bool isV5thDimValid = expected5thDim == ifaContext_->value.shape[4];
        OP_CHECK_IF(!isV3rdDimValid || !isV5thDimValid,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "value", vShapeStr,
                                                          "The third and fifth dimensions must be " +
                                                              std::to_string(expected3rdDim) + " and " +
                                                              std::to_string(expected5thDim)),
                    return custom::graphStatus::GRAPH_FAILED);
    }
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaAntiquantTensor() const
{
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaBlockTable() const
{
    OP_CHECK_IF(!pageAttentionFlag_,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "block_table",
                                                         "Required for IFA GQA with KV NZ antiquant"),
                return custom::graphStatus::GRAPH_FAILED);
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaTensorEmpty() const
{
    OP_CHECK_IF(ifaContext_->pseShift.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "pse_shift",
                                                         "PseShift not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->actualSeqLengthsQ.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    ifaContext_->opName, "actual_seq_qlen",
                    "The query's actual sequence lengths not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->deqScale1.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "deq_scale1",
                                                         "deqScale1 not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->quantScale1.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "quant_scale1",
                                                         "quantScale1 not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->deqScale2.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "deq_scale2",
                                                         "deqScale2 not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->quantScale2.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "quant_scale_out",
                                                 "the output's dequant scale not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->quantOffset2.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "quant_offset_out",
                                                 "the output's dequant offset not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->antiquantScale.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "antiquant_scale",
                                                         "antiquantScale not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->antiquantOffset.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "antiquant_offset",
                                                         "antiquantOffset not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->queryPaddingSize.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "query_padding_size",
                                                         "queryPaddingSize not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->kvPaddingSize.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "kv_padding_size",
                                                         "kvPaddingSize not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->keyAntiquantOffset.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "dequant_offset_key",
                                                 "the key's dequant offset not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->valueAntiquantOffset.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "dequant_offset_value",
                                                 "the value's dequant offset not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->keySharedPrefix.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_shared_prefix",
                                                         "keySharedPrefix not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->valueSharedPrefix.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "value_shared_prefix",
                                                         "valueSharedPrefix not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->actualSharedPrefixLen.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "actual_shared_prefix_len",
                                                         "actualSharedPrefixLen not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->queryRope.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "query_rope",
                                                         "queryRope not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->keyRope.hasValue,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "key_rope",
                                                         "keyRope not support for IFA GQA with KV NZ!"),
                return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->keyRopeAntiquantScale.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "dequant_scale_key_rope",
                                                 "the key_rope's dequant scale not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(
        ifaContext_->dequantScaleQuery.hasValue,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "dequant_scale_query",
                                                 "The query's dequant scale not support for IFA GQA with KV NZ!"),
        return custom::graphStatus::GRAPH_FAILED);
    OP_CHECK_IF(ifaContext_->lseOut.GetShapeSize() != 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "return_softmax_lse",
                                                         "Not supported for IFA GQA with KV NZ"),
                return custom::graphStatus::GRAPH_FAILED);
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaSeqSize() const
{
    std::string layout(ifaContext_->layOut);
    if (layout == "TND" && isWorkspace_) { // tiling下沉场景
        return custom::graphStatus::GRAPH_SUCCESS;
    }
    if (qSeqSize_ == 1U) {
        if (layout == "TND") { // TND MTP场景qSeqSize有可能为1，也需要支持sparseMode3
            OP_CHECK_IF(
                (sparseMode_ != 0 && sparseMode_ != 3),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                                      "Only 0 or 3 is supported when query is 1 and layout is TND"),
                return custom::graphStatus::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(
                (sparseMode_ != 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                                      "Only 0 is supported when query is 1"),
                return custom::graphStatus::GRAPH_FAILED);
        }
    } else if (qSeqSize_ > 1U) {
        OP_CHECK_IF(
            (sparseMode_ != 3), // when qs bigger than 1, sparse mode only support 3
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "sparse_mode", std::to_string(sparseMode_),
                                                  "Only 3 is supported when query S is greater than 1"),
            return custom::graphStatus::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "query",
                                              GetTensorDimString(ifaContext_->query.shape),
                                              "Query sequence length must be positive");
        return custom::graphStatus::GRAPH_FAILED;
    }
    if (sparseMode_ == 0) {
        OP_CHECK_IF(ifaContext_->attenMask.hasValue,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        ifaContext_->opName, "atten_mask",
                        "attenMask should be null for IFA GQA with KV NZ when sparseMode 0!"),
                    return custom::graphStatus::GRAPH_FAILED);
    } else {
        auto& attenMaskShape = ifaContext_->attenMask.shape;
        auto& attenMaskTensor = ifaContext_->attenMask;
        OP_CHECK_IF(attenMaskShape.size() == 0 || !attenMaskTensor.hasValue, // mask shape: 2048*2048
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(ifaContext_->opName, "atten_mask",
                                                             "A nonempty shape is required when sparseMode is 3"),
                    return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(
            attenMaskTensor.shape.size() != 2U, // mask shape: 2048*2048
            OP_LOGE_FOR_INVALID_SHAPEDIM(ifaContext_->opName, "atten_mask", std::to_string(attenMaskShape.size()), "2"),
            return custom::graphStatus::GRAPH_FAILED);
        OP_CHECK_IF(attenMaskTensor.shape[0] != 2048U || attenMaskTensor.shape[1] != 2048U, // mask shape: 2048*2048
                    OP_LOGE_FOR_INVALID_SHAPE(ifaContext_->opName, "atten_mask", GetTensorDimString(attenMaskShape),
                                              "[2048, 2048]"),
                    return custom::graphStatus::GRAPH_FAILED);
    }
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaAttribute() const
{
    OP_CHECK_IF(headDim_ != 128U, // 128: D dim
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(ifaContext_->opName, "query",
                                                      GetTensorDimString(ifaContext_->query.shape),
                                                      "The head dimension must be 128 in IFA GQA with KV NZ"),
                return custom::graphStatus::GRAPH_FAILED);

    std::string layout(ifaContext_->layOut);
    OP_CHECK_IF(layout != "BSH" && layout != "BSND" && layout != "BNSD" && layout != "TND",
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "input_layout", layout,
                                                      "Only BSH, BSND, BNSD or TND is supported"),
                return custom::graphStatus::GRAPH_FAILED);

    int64_t keyAntiquantMode = ifaContext_->keyAntiquantMode;
    int64_t valueAntiquantMode = ifaContext_->valueAntiquantMode;
    OP_CHECK_IF(antiquantMode_ == PER_CHANNEL_MODE && (keyAntiquantMode != 0 || valueAntiquantMode != 0),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    ifaContext_->opName, "key_quant_mode, value_quant_mode",
                    std::to_string(keyAntiquantMode) + ", " + std::to_string(valueAntiquantMode),
                    "Both values must be 0 in GQA per-channel antiquant"),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(antiquantMode_ == PER_TOKEN_MODE && (keyAntiquantMode != 1 || valueAntiquantMode != 1),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    ifaContext_->opName, "key_quant_mode, value_quant_mode",
                    std::to_string(keyAntiquantMode) + ", " + std::to_string(valueAntiquantMode),
                    "Both values must be 1 in GQA per-token antiquant"),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(blockSize_ != 128U && blockSize_ != 512U, // block size only support 128 and 512 in GQA
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "block_size", std::to_string(blockSize_),
                                                      "Only 128 and 512 are supported in GQA"),
                return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(
        (innerPrecise_ != IFA_HIGH_PERFORMANCE),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(ifaContext_->opName, "inner_precise", std::to_string(innerPrecise_),
                                              "Only 1 is supported in GQA antiquant with KV NZ"),
        return custom::graphStatus::GRAPH_FAILED);

    OP_CHECK_IF(CheckGqaSeqSize() != custom::graphStatus::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(ifaContext_->opName, "Invalid query S %u with sparseMode %u and attenMask",
                                       qSeqSize_, sparseMode_),
                return custom::graphStatus::GRAPH_FAILED);

    if (CheckDefaultMisc("IFA GQA with KV NZ") != custom::graphStatus::GRAPH_SUCCESS ||
        CheckGqaDefault() != custom::graphStatus::GRAPH_SUCCESS) {
        return custom::graphStatus::GRAPH_FAILED;
    }
    return custom::graphStatus::GRAPH_SUCCESS;
}

custom::graphStatus IFATiling::CheckGqaDefault() const
{
    int64_t queryQuantMode = ifaContext_->queryQuantMode;
    OP_CHECK_IF(queryQuantMode != DEQUANT_PER_CHANNEL_MODE,
                OP_LOGE_FOR_INVALID_VALUE(ifaContext_->opName, "query_quant_mode", std::to_string(queryQuantMode),
                                          std::to_string(DEQUANT_PER_CHANNEL_MODE)),
                return custom::graphStatus::GRAPH_FAILED);
    return custom::graphStatus::GRAPH_SUCCESS;
}
} // namespace optiling
