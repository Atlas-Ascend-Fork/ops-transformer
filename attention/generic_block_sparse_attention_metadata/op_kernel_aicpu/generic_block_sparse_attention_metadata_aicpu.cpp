/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log.h"
#include "generic_block_sparse_attention_metadata_aicpu.h"

#include "cpu_kernel_utils.h"

namespace aicpu {
namespace {

constexpr uint32_t KERNEL_STATUS_OK = 0U;
constexpr uint32_t KERNEL_STATUS_PARAM_INVALID = 1U;
constexpr int32_t TND_SPARSE_BLOCK_IDX_DIM_NUM = 3;
constexpr int32_t TND_SPARSE_BLOCK_COUNT_DIM_NUM = 2;
constexpr int32_t TND_BLOCK_CAPACITY_DIM_INDEX = 2;
constexpr int64_t GBSA_UNION_MAX_ROWS = 128;
constexpr int64_t GBSA_QUANT_TYPE_A8C4 = 8;
constexpr uint32_t GBSA_A8C4_MAX_Q_SEQ_LEN = 16U;

bool HasTensorShape(const Tensor* tensor)
{
    return tensor != nullptr && tensor->GetTensorShape() != nullptr;
}

bool HasTensorData(const Tensor* tensor)
{
    return tensor != nullptr && tensor->GetData() != nullptr;
}

} // namespace

uint32_t GenericBlockSparseAttentionMetadataAicpu::Compute(CpuKernelContext& ctx)
{
    return Prepare(ctx) && GenerateMetadata(ctx) ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
}

bool GenericBlockSparseAttentionMetadataAicpu::Prepare(CpuKernelContext& ctx)
{
    sparseBlockIdx_ = ctx.Input(static_cast<uint32_t>(ParamId::SPARSE_BLOCK_IDX));
    sparseBlockCount_ = ctx.Input(static_cast<uint32_t>(ParamId::SPARSE_BLOCK_COUNT));
    cuSeqLengths_ = ctx.Input(static_cast<uint32_t>(ParamId::CU_SEQ_LENGTHS));
    seqUsedQ_ = ctx.Input(static_cast<uint32_t>(ParamId::SEQ_USED_Q));
    cuSeqLengthsKv_ = ctx.Input(static_cast<uint32_t>(ParamId::CU_SEQ_LENGTHS_KV));
    seqUsedKv_ = ctx.Input(static_cast<uint32_t>(ParamId::SEQ_USED_KV));
    metadata_ = ctx.Output(static_cast<uint32_t>(ParamId::METADATA));
    // An omitted optional input is represented by an empty Tensor in the AICPU context.
    if (!HasTensorData(cuSeqLengths_)) {
        cuSeqLengths_ = nullptr;
    }
    if (!HasTensorData(seqUsedQ_)) {
        seqUsedQ_ = nullptr;
    }

    if (!HasTensorData(cuSeqLengthsKv_)) {
        cuSeqLengthsKv_ = nullptr;
    }
    if (!HasTensorData(seqUsedKv_)) {
        seqUsedKv_ = nullptr;
    }

    // Optional for compatibility with callers predating quantization-aware scheduling.
    quantType_ = 0;
    GetAttrValueOpt(ctx, "quant_type", quantType_);
    softmaxPrecision_ = 0;
    GetAttrValueOpt(ctx, "softmax_precision", softmaxPrecision_);
    int64_t scheduleArchRaw = -1;
    GetAttrValueOpt(ctx, "schedule_arch", scheduleArchRaw);
    if (scheduleArchRaw == static_cast<int64_t>(GbsaSchedule::ScheduleArch::ARCH35)) {
        scheduleArch_ = GbsaSchedule::ScheduleArch::ARCH35;
    } else if (scheduleArchRaw == static_cast<int64_t>(GbsaSchedule::ScheduleArch::ARCH22)) {
        scheduleArch_ = GbsaSchedule::ScheduleArch::ARCH22;
    } else if (scheduleArchRaw == static_cast<int64_t>(GbsaSchedule::ScheduleArch::ARCH92)) {
        scheduleArch_ = GbsaSchedule::ScheduleArch::ARCH92;
    } else if (scheduleArchRaw == static_cast<int64_t>(GbsaSchedule::ScheduleArch::LEGACY)) {
        scheduleArch_ = GbsaSchedule::ScheduleArch::LEGACY;
    } else {
        scheduleArch_ = GbsaSchedule::IsArch35OnlyQuant(quantType_) ? GbsaSchedule::ScheduleArch::ARCH35 :
                                                                      GbsaSchedule::ScheduleArch::LEGACY;
    }
    const bool attrsValid =
        GetAttrValue(ctx, "max_q_seq_len", maxQSeqLen_) && GetAttrValue(ctx, "num_q_heads", numQHeads_) &&
        GetAttrValue(ctx, "num_kv_heads", numKvHeads_) && GetAttrValue(ctx, "head_dim", headDim_) &&
        GetAttrValue(ctx, "block_shape_x", blockShapeX_) && GetAttrValue(ctx, "block_shape_y", blockShapeY_) &&
        GetAttrValue(ctx, "is_packed_gqa", isPackedGQA_) && GetAttrValue(ctx, "q_input_layout", qInputLayout_) &&
        GetAttrValue(ctx, "aic_core_num", aicCoreNum_) &&
        GetAttrValue(ctx, "residual_block_mode", residualBlockMode_) &&
        GetAttrValue(ctx, "is_consistent_topk", isConsistentTopk_) && GetAttrValue(ctx, "mask_type", maskType_);
    return attrsValid && (maskType_ == 0 || maskType_ == 1 || maskType_ == 3) && CheckInputs();
}

bool GenericBlockSparseAttentionMetadataAicpu::CheckOptionalTensor(const Tensor* tensor, DataType dataType,
                                                                   int64_t elementNum, const char* tensorName) const
{
    if (tensor == nullptr) {
        return true;
    }
    if (!HasTensorShape(tensor) || !HasTensorData(tensor) || tensor->GetDataType() != dataType ||
        tensor->GetTensorShape()->GetDims() != 1 || tensor->GetTensorShape()->GetDimSize(0) != elementNum) {
        KERNEL_LOG_ERROR("%s has invalid dtype or shape.", tensorName);
        return false;
    }
    return true;
}

bool GenericBlockSparseAttentionMetadataAicpu::CheckInputs()
{
    using namespace optiling::generic_block_sparse_attention_metadata;
    // Keep memory-safety checks at the AICPU boundary because the kernel can be reused independently of ACLNN.
    if (!HasTensorShape(sparseBlockIdx_) || !HasTensorShape(sparseBlockCount_) || !HasTensorData(sparseBlockCount_) ||
        !HasTensorData(metadata_)) {
        KERNEL_LOG_ERROR("sparse block tensors and metadata must be valid.");
        return false;
    }
    const bool unified = GbsaSchedule::UsesUnifiedSections(quantType_, maskType_, scheduleArch_);
    if (sparseBlockIdx_->GetDataType() != DT_INT32 || sparseBlockCount_->GetDataType() != DT_INT32 ||
        metadata_->GetDataType() != DT_INT32 || metadata_->GetTensorShape() == nullptr ||
        metadata_->GetTensorShape()->GetDims() != 1 ||
        !IsValidMetadataCapacity(metadata_->GetTensorShape()->GetDimSize(0))) {
        KERNEL_LOG_ERROR("sparse block tensors and metadata must be INT32 with valid shapes.");
        return false;
    }
    if (maskType_ == 3 && (isPackedGQA_ != 1 || numKvHeads_ < 1 || residualBlockMode_ != 0 || isConsistentTopk_ != 0)) {
        KERNEL_LOG_ERROR("Union mode requires packed GQA, kvHeads>=1, residual_block_mode=0 and is_consistent_topk=0.");
        return false;
    }
    if (maskType_ == 3 && !generic_block_sparse_attention_metadata::IsUnionQuantTypeSupported(quantType_)) {
        KERNEL_LOG_ERROR("Union mode only supports quantType=0 or 5, got %lld.", quantType_);
        return false;
    }
    const bool isValidBlockShapeX = maskType_ == 3 ? IsSupportedUnionSize(blockShapeX_) : blockShapeX_ == 1;
    if (!isValidBlockShapeX) {
        KERNEL_LOG_ERROR("block_shape_x=%lld invalid for mask_type=%lld; expected 1 for regular mode or an even"
                         " value in [2, 16] for Union.",
                         blockShapeX_, maskType_);
        return false;
    }

    if (qInputLayout_ != "TND" && qInputLayout_ != "BSND" && qInputLayout_ != "BNSD") {
        KERNEL_LOG_ERROR("q_input_layout only supports TND, BSND or BNSD.");
        return false;
    }
    if ((qInputLayout_ != "TND" && maxQSeqLen_ <= 0) || numQHeads_ <= 0 || numKvHeads_ <= 0 || headDim_ <= 0 ||
        blockShapeY_ <= 0 || blockShapeY_ > 256 || (isPackedGQA_ != 0 && isPackedGQA_ != 1) ||
        !generic_block_sparse_attention_metadata::IsPhysicalCoreCountValid(aicCoreNum_, unified, quantType_,
                                                                           scheduleArch_) ||
        (residualBlockMode_ != 0 && residualBlockMode_ != 1) || (isConsistentTopk_ != 0 && isConsistentTopk_ != 1)) {
        KERNEL_LOG_ERROR("Invalid scheduling attrs for GenericBlockSparseAttentionMetadata.");
        return false;
    }

    if (maskType_ == 3) {
        const int64_t groupSize = numQHeads_ / numKvHeads_;
        if (groupSize > GBSA_UNION_MAX_ROWS / blockShapeX_) {
            KERNEL_LOG_ERROR(
                "Union requires block_shape_x * groupSize <= %lld, got block_shape_x=%lld, groupSize=%lld.",
                GBSA_UNION_MAX_ROWS, blockShapeX_, groupSize);
            return false;
        }
    }

    if (quantType_ == GBSA_QUANT_TYPE_A8C4 && maxQSeqLen_ > GBSA_A8C4_MAX_Q_SEQ_LEN) {
        KERNEL_LOG_ERROR("A8C4 requires max_q_seq_len <= %u.", GBSA_A8C4_MAX_Q_SEQ_LEN);
        return false;
    }
    const int64_t sparseHeadNum = isPackedGQA_ == 1 ? numKvHeads_ : numQHeads_;
    const auto idxShape = sparseBlockIdx_->GetTensorShape();
    const auto countShape = sparseBlockCount_->GetTensorShape();
    if (idxShape->GetDims() != TND_SPARSE_BLOCK_IDX_DIM_NUM ||
        countShape->GetDims() != TND_SPARSE_BLOCK_COUNT_DIM_NUM || idxShape->GetDimSize(0) != sparseHeadNum ||
        countShape->GetDimSize(0) != sparseHeadNum || countShape->GetDimSize(1) != idxShape->GetDimSize(1)) {
        KERNEL_LOG_ERROR("Sparse block tensor shapes do not match attrs.");
        return false;
    }
    qBlockStorageNum_ = idxShape->GetDimSize(1);
    blockIndexStride_ = idxShape->GetDimSize(TND_BLOCK_CAPACITY_DIM_INDEX);
    if (qInputLayout_ == "TND") {
        if (!HasTensorShape(cuSeqLengths_) || cuSeqLengths_->GetTensorShape()->GetDims() != 1) {
            KERNEL_LOG_ERROR("cu_seq_lengths is required for TND query.");
            return false;
        }
        batchSize_ = cuSeqLengths_->GetTensorShape()->GetDimSize(0) - 1;
    } else if (maskType_ == 3) {
        if (!HasTensorShape(seqUsedQ_) || seqUsedQ_->GetTensorShape()->GetDims() != 1 || seqUsedKv_ == nullptr) {
            KERNEL_LOG_ERROR("Batched union requires seq_used_q and seq_used_kv.");
            return false;
        }
        batchSize_ = seqUsedQ_->GetTensorShape()->GetDimSize(0);
    } else {
        if (qBlockStorageNum_ % maxQSeqLen_ != 0 || seqUsedQ_ == nullptr || seqUsedKv_ == nullptr) {
            KERNEL_LOG_ERROR("Batched layouts require valid Q storage capacity and seq_used_q/seq_used_kv.");
            return false;
        }
        batchSize_ = qBlockStorageNum_ / maxQSeqLen_;
    }
    if (batchSize_ < 0 || qBlockStorageNum_ < 0 || blockIndexStride_ <= 0) {
        KERNEL_LOG_ERROR("Invalid batch, Q block or sparse block capacity.");
        return false;
    }
    return CheckOptionalTensor(cuSeqLengths_, DT_INT64, batchSize_ + 1, "cu_seq_lengths") &&
           CheckOptionalTensor(seqUsedQ_, DT_INT32, batchSize_, "seq_used_q") &&
           CheckOptionalTensor(cuSeqLengthsKv_, DT_INT64, batchSize_ + 1, "cu_seq_lengths_kv") &&
           CheckOptionalTensor(seqUsedKv_, DT_INT32, batchSize_, "seq_used_kv");
}

bool GenericBlockSparseAttentionMetadataAicpu::GenerateMetadata(const CpuKernelContext& ctx) const
{
    using namespace generic_block_sparse_attention_metadata;
    ScheduleInput input;
    input.metadataCapacity = static_cast<size_t>(metadata_->GetTensorShape()->GetDimSize(0));
    input.batchSize = batchSize_;
    input.numQHeads = numQHeads_;
    input.numKvHeads = numKvHeads_;
    input.headDim = headDim_;
    input.blockShapeX = blockShapeX_;
    input.blockShapeY = blockShapeY_;
    input.blockIndexStride = blockIndexStride_;
    input.qBlockStorageNum = qBlockStorageNum_;
    input.isPackedGQA = isPackedGQA_;
    input.residualBlockMode = residualBlockMode_;
    input.isConsistentTopk = isConsistentTopk_;
    input.maskType = maskType_;
    input.quantType = quantType_;
    input.softmaxPrecision = softmaxPrecision_;
    input.arch = scheduleArch_;
    input.isTnd = qInputLayout_ == "TND";
    input.aicCoreNum = aicCoreNum_;
    input.sparseBlockIdx = static_cast<const int32_t*>(sparseBlockIdx_->GetData());
    input.parallelFor = [&ctx](int64_t total, int64_t grain, const RangeWork& work) {
        return CpuKernelUtils::ParallelFor(ctx, total, grain, work) == 0U;
    };

    const bool tnd = qInputLayout_ == "TND";
    const SequenceLengths lengths{
        tnd ? static_cast<const int64_t*>(cuSeqLengths_->GetData()) : nullptr,
        seqUsedQ_ != nullptr ? static_cast<const int32_t*>(seqUsedQ_->GetData()) : nullptr,
        tnd && cuSeqLengthsKv_ != nullptr ? static_cast<const int64_t*>(cuSeqLengthsKv_->GetData()) : nullptr,
        seqUsedKv_ != nullptr ? static_cast<const int32_t*>(seqUsedKv_->GetData()) : nullptr};
    const int64_t maxQTokens =
        quantType_ == GBSA_QUANT_TYPE_A8C4 && maxQSeqLen_ <= 0 ? GBSA_A8C4_MAX_Q_SEQ_LEN : maxQSeqLen_;
    if (!BuildSequenceLayout(lengths, maxQTokens, input)) {
        KERNEL_LOG_ERROR("Invalid Q or KV sequence lengths for layout %s, max_q_seq_len=%lld.", qInputLayout_.c_str(),
                         maxQTokens);
        return false;
    }

    ScheduleResult result;
    const auto* counts = static_cast<const int32_t*>(sparseBlockCount_->GetData());
    const auto scheduleStatus = BuildSchedule(input, counts, result);
    if (scheduleStatus != BSAScheduleStatus::BSA_SUCCESS) {
        KERNEL_LOG_ERROR("Failed to build metadata schedule, status=%u.", static_cast<uint32_t>(scheduleStatus));
        return false;
    }
    auto* metadata =
        static_cast<optiling::generic_block_sparse_attention_metadata::MetadataType*>(metadata_->GetData());
    const auto encodeStatus = EncodeMetadata(result, metadata, input.metadataCapacity);
    if (encodeStatus != BSAScheduleStatus::BSA_SUCCESS) {
        KERNEL_LOG_ERROR("Failed to encode metadata, status=%u.", static_cast<uint32_t>(encodeStatus));
        return false;
    }
    return true;
}

namespace {
const char* KERNEL_TYPE = "GenericBlockSparseAttentionMetadata";
REGISTER_CPU_KERNEL(KERNEL_TYPE, GenericBlockSparseAttentionMetadataAicpu);
} // namespace

} // namespace aicpu
