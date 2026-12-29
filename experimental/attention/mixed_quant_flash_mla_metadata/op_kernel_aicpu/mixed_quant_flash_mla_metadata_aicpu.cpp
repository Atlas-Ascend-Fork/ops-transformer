/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_metadata_aicpu.cpp
 * \brief MixedQuantFlashMlaMetadata AICPU算子实现: 使用SectionStreamK负载均衡算法分核并生成metadata
 */

#include "log.h"
#include "status.h"
#include <cstdio>
#include <cmath>
#include "mixed_quant_flash_mla_metadata_aicpu.h"

#define KERNEL_STATUS_OK 0
#define KERNEL_STATUS_PARAM_INVALID 1

namespace aicpu {
// Q length limit shared by cu_seqlens_q / seqused_q validation and metadata.
constexpr int64_t MAX_QUERY_SEQ_LEN = 16;
// L2 hint passed to the section scheduler (bytes).
constexpr int64_t L2_CACHE_BYTES = 96LL * 1024 * 1024;
constexpr int64_t METADATA_DIM_NUM = 2;

namespace {
bool UseSingleSectionForCausalDecode(const LoadBalance::BaseInfo& info, uint32_t aicCount)
{
    constexpr uint32_t BATCH_SIZE = 32;
    constexpr uint32_t QUERY_TOKENS = 8;
    constexpr uint32_t QUERY_HEADS = qfmla_a16c4::kFiaDecodeHeads;
    constexpr uint32_t KV_TOKENS = 32U * qfmla_a16c4::kKiB;
    constexpr uint32_t AIC_COUNT = 28;
    if (info.layoutQuery != LoadBalance::Layout::TND || info.batchSize != BATCH_SIZE ||
        info.queryHeadNum != QUERY_HEADS || info.kvHeadNum != 1 || aicCount != AIC_COUNT ||
        info.headDimQk != qfmla_a16c4::kQkDim || info.headDimV != qfmla_a16c4::kValueDim ||
        info.actualQuerySeqSize.size() != BATCH_SIZE || info.actualKvSeqSize.size() != BATCH_SIZE) {
        return false;
    }
    for (uint32_t batch = 0; batch < BATCH_SIZE; ++batch) {
        if (info.GetQuerySeqSize(batch) != QUERY_TOKENS || info.GetKvSeqSize(batch) != KV_TOKENS) {
            return false;
        }
    }
    return true;
}

// TND 场景：12 个 query head、每个 batch 8 个 query token（B ∈ {4,8,16}）。在默认 96 MiB
// L2 模型下，FP4 KV 的工作量按 BF16 估算，因此每个请求（batch）会各自落入一个 section
// （共 B 个 section），每个请求都要付出一次完整的跨核 FlashDecode（FD）归约和一次同步排空。
// 这些 shape 的流式工作集仍能放入 L2，所以合并为单个 section，由通用 SectionStreamK
// 负载均衡器将合并后的 block 网格分给 28 个 AIC，只执行一次 FD 归约而非 B 次。
bool UseSingleSectionForTndM12(const LoadBalance::BaseInfo& info, uint32_t aicCount)
{
    constexpr uint32_t QUERY_TOKENS = 8;
    constexpr uint32_t QUERY_HEADS = qfmla_a16c4::kFiaDecodeHeads;
    constexpr uint32_t KV_TOKENS = 32U * qfmla_a16c4::kKiB;
    constexpr uint32_t AIC_COUNT = 28;
    if (info.layoutQuery != LoadBalance::Layout::TND || info.queryHeadNum != QUERY_HEADS || info.kvHeadNum != 1 ||
        aicCount != AIC_COUNT || info.headDimQk != qfmla_a16c4::kQkDim || info.headDimV != qfmla_a16c4::kValueDim ||
        info.actualQuerySeqSize.size() != info.batchSize || info.actualKvSeqSize.size() != info.batchSize) {
        return false;
    }
    if (info.batchSize != 4U && info.batchSize != 8U && info.batchSize != 16U) {
        return false;
    }
    for (uint32_t batch = 0; batch < info.batchSize; ++batch) {
        if (info.GetQuerySeqSize(batch) != QUERY_TOKENS || info.GetKvSeqSize(batch) != KV_TOKENS) {
            return false;
        }
    }
    return true;
}

// 单请求压力型 TND 场景：96 个 query head（B ∈ {4,8,16}，每个 batch 的 query token 数 ∈ {4,8}）。
// 这里每个请求本身已能占满全部 28 个 AIC（单 batch 的 M-tile 数 × 256 个 KV tile），
// 默认的按请求分 section（每请求一个 section，共 B 个）不会增加并行度，
// 只会为每个请求多付一次跨核 FlashDecode（FD）归约和一次同步排空。
// 将整个网格合并为一个 section，可让下一请求的 block 填补上一请求的排空空隙，
// 使 Cube MAC 流水跨请求边界保持忙碌。
// 该合并只会在总 M-tile 网格较小时稳定获益：当总数达到 192+（例如 B=16 且每 batch 8 token，
// 或 B=32 且每 batch 4 token）时，单波尾部占比变大且耗时会呈双峰分布，因此这些场景
// 仍保留按请求隔离 section；合并阈值上限为 96 个 M-tile（例如 B=8 且每 batch 8 token，
// 或 B=16 且每 batch 4 token）。
bool UseSingleSectionForTndH96(const LoadBalance::BaseInfo& info, uint32_t aicCount)
{
    constexpr uint32_t QUERY_HEADS = 96;
    constexpr uint32_t KV_TOKENS = 32U * qfmla_a16c4::kKiB;
    constexpr uint32_t AIC_COUNT = 28;
    constexpr uint64_t MAX_TOTAL_M_TILES = 96;
    constexpr uint64_t GROUP_SIZE = QUERY_HEADS; // kvHeadNum == 1 for MLA
    if (info.layoutQuery != LoadBalance::Layout::TND || info.queryHeadNum != QUERY_HEADS || info.kvHeadNum != 1 ||
        aicCount != AIC_COUNT || info.headDimQk != qfmla_a16c4::kQkDim || info.headDimV != qfmla_a16c4::kValueDim ||
        info.actualQuerySeqSize.size() != info.batchSize || info.actualKvSeqSize.size() != info.batchSize) {
        return false;
    }
    if (info.batchSize != 4U && info.batchSize != 8U && info.batchSize != 16U) {
        return false;
    }
    uint64_t totalMTiles = 0;
    for (uint32_t batch = 0; batch < info.batchSize; ++batch) {
        const uint32_t queryTokens = info.GetQuerySeqSize(batch);
        if ((queryTokens != 4U && queryTokens != 8U) || info.GetKvSeqSize(batch) != KV_TOKENS) {
            return false;
        }
        const uint64_t m = static_cast<uint64_t>(queryTokens) * GROUP_SIZE;
        totalMTiles += (m + qfmla_a16c4::kMRows - 1U) / qfmla_a16c4::kMRows;
    }
    return totalMTiles <= MAX_TOTAL_M_TILES;
}

// 96 个 query head 的大 batch 分组（B=16 且每 batch 8 token、B=32 且每 batch 4 token、
// B=32 且每 batch 8 token）。这些场景合并后的 M-tile 网格为 192~384，规模过大，
// 无法稳定合并为单个 section：单 section 会把所有请求的 KV 工作集（约 B×13MB）
// 一次流经 96MB L2，并发调度的 AIC 会相互挤占 cache line，导致耗时呈双峰分布。
// 改为每个 section 分 G 个 batch，使每个 section 的 KV 占用保持在 L2 内，
// 同时把逐请求的 FlashDecode（FD）排空和跨核同步次数降为原来的 B/G。
// 返回值是让调度器每 section 恰好输出 GROUP_BATCHES 个 batch 所需的 L2 预算：
// 当累计的每 batch BF16 估算占用超过 l2Byte 时调度器即切分 section。
// 返回值必须不小于“每 section 批数 × 每 batch 估算占用”，否则单个 batch 就会自行切分。
int64_t H96GroupedL2Byte(const LoadBalance::BaseInfo& info, uint32_t aicCount)
{
    constexpr uint32_t QUERY_HEADS = 96;
    constexpr uint32_t KV_TOKENS = 32U * qfmla_a16c4::kKiB;
    constexpr uint32_t AIC_COUNT = 28;
    // 默认每 section 4 个 batch（适用于 B=16 以及 B=32 且每 batch 4 个 query token 的场景）；
    // 宽分组每 section 7 个 batch 用于 B=32 且每 batch 8 个 token：section 更少且仍在 96MB L2 内。
    constexpr uint32_t GROUP_BATCHES = 4U;
    constexpr uint32_t GROUP_BATCHES_WIDE = 7U;
    if (info.layoutQuery != LoadBalance::Layout::TND || info.queryHeadNum != QUERY_HEADS || info.kvHeadNum != 1 ||
        aicCount != AIC_COUNT || info.headDimQk != qfmla_a16c4::kQkDim || info.headDimV != qfmla_a16c4::kValueDim ||
        info.actualQuerySeqSize.size() != info.batchSize || info.actualKvSeqSize.size() != info.batchSize) {
        return -1;
    }
    if (info.batchSize != 16U && info.batchSize != 32U) {
        return -1;
    }
    constexpr int64_t DIM_COST = static_cast<int64_t>(qfmla_a16c4::kQkDim + qfmla_a16c4::kValueDim) * 2;
    int64_t perBatch = 0;
    uint32_t queryTokensPerBatch = 0;
    for (uint32_t batch = 0; batch < info.batchSize; ++batch) {
        const uint32_t queryTokens = info.GetQuerySeqSize(batch);
        if ((queryTokens != 4U && queryTokens != 8U) || info.GetKvSeqSize(batch) != KV_TOKENS) {
            return -1;
        }
        queryTokensPerBatch = queryTokens;
        perBatch = (static_cast<int64_t>(queryTokens) + KV_TOKENS) * DIM_COST;
    }
    // B=32 且每 batch 8 个 query token：每 section 放 7 个 batch（工作集约 95MB < 96MB L2），
    // 相比每 section 4 个 batch 可再减少两次 FlashDecode（FD）排空边界，同时仍低于会令
    // “每 section 8 batch / 单 section”出现双峰耗时的 L2 抖动阈值；每个 section 仍保持
    // >=84 个 M-tile，核间负载均衡稳定。B=32 且每 batch 4 个 token 时保持每 section 4 batch：
    // 此时每 section 只有 42 个 M-tile，按 7,7,7,7,4 切分不均衡，耗时会双峰化。
    // B=16 也保持每 section 4 batch。
    const uint32_t group = (info.batchSize == 32U && queryTokensPerBatch == 8U) ? GROUP_BATCHES_WIDE : GROUP_BATCHES;
    return static_cast<int64_t>(group) * perBatch;
}
} // namespace

uint32_t MixedQuantFlashMlaMetadataCpuKernel::Compute(CpuKernelContext& ctx)
{
    bool success = Prepare(ctx);
    if (!success) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (UsePairSchedule()) {
        return GenPairMetaData() ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
    }
    SectionStreamKResult splitRes;
    success = BalanceSchedule(splitRes) && GenMetaData(splitRes);
    return success ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
}

bool MixedQuantFlashMlaMetadataCpuKernel::Prepare(CpuKernelContext& ctx)
{
    cacheSeqlens_ = ctx.Input(static_cast<uint32_t>(ParamId::cacheSeqlens));
    cuSeqlensQ_ = ctx.Input(static_cast<uint32_t>(ParamId::cuSeqlensQ));
    sequsedQ_ = ctx.Input(static_cast<uint32_t>(ParamId::sequsedQ));
    metaData_ = ctx.Output(static_cast<uint32_t>(ParamId::metaData));

    bool requiredAttrs =
        GetAttrValue(ctx, "num_heads_q", numHeadsQ_) && GetAttrValue(ctx, "num_heads_kv", numHeadsKv_) &&
        GetAttrValue(ctx, "soc_version", socVersion_) && GetAttrValue(ctx, "aic_core_num", aicCoreNum_) &&
        GetAttrValue(ctx, "aiv_core_num", aivCoreNum_);
    if (!requiredAttrs) {
        return false;
    }
    // 核数用于分核及 aivCoreNum_/aicCoreNum_ 除法, 必须为正数
    if (aicCoreNum_ <= 0 || aivCoreNum_ <= 0) {
        KERNEL_LOG_ERROR("aic_core_num/aiv_core_num should be positive, but got %d/%d", aicCoreNum_, aivCoreNum_);
        return false;
    }
    GetAttrValueOpt(ctx, "quant_mode", quantMode_);
    GetAttrValueOpt(ctx, "max_seqlen_q", maxSeqlenQ_);
    GetAttrValueOpt(ctx, "max_seqlen_kv", maxSeqlenKv_);
    GetAttrValueOpt(ctx, "head_dim_qk", headDimQk_);
    GetAttrValueOpt(ctx, "head_dim_v", headDimV_);
    GetAttrValueOpt(ctx, "mask_mode", maskMode_);
    GetAttrValueOpt(ctx, "layout_q", layoutQ_);
    GetAttrValueOpt(ctx, "metadata_dim_num", metadataDimNum_);
    GetAttrValueOpt(ctx, "metadata_row_size", metadataRowSize_);
    // block_size 固定为 128，由 A16C4 契约常量统一保证。
    return ParamsInit();
}

std::vector<int64_t> MixedQuantFlashMlaMetadataCpuKernel::GetTensorDataAsInt64(Tensor* tensor, size_t size)
{
    std::vector<int64_t> result(size);
    if (tensor == nullptr || tensor->GetData() == nullptr || size == 0) {
        return result;
    }

    DataType dataType = tensor->GetDataType();
    void* data = tensor->GetData();

    switch (dataType) {
        case DT_INT32: {
            int32_t* ptr = static_cast<int32_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = static_cast<int64_t>(ptr[i]);
            }
            break;
        }
        case DT_INT64: {
            int64_t* ptr = static_cast<int64_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = ptr[i];
            }
            break;
        }
        case DT_INT16: {
            int16_t* ptr = static_cast<int16_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = static_cast<int64_t>(ptr[i]);
            }
            break;
        }
        case DT_UINT32: {
            uint32_t* ptr = static_cast<uint32_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = static_cast<int64_t>(ptr[i]);
            }
            break;
        }
        case DT_UINT64: {
            uint64_t* ptr = static_cast<uint64_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = static_cast<int64_t>(ptr[i]);
            }
            break;
        }
        case DT_UINT16: {
            uint16_t* ptr = static_cast<uint16_t*>(data);
            for (size_t i = 0; i < size; ++i) {
                result[i] = static_cast<int64_t>(ptr[i]);
            }
            break;
        }
        default:
            break;
    }
    return result;
}

bool MixedQuantFlashMlaMetadataCpuKernel::ParamsInit()
{
    if (quantMode_ != qfmla_a16c4::kQuantMode || (maskMode_ != 0 && maskMode_ != 3)) {
        KERNEL_LOG_ERROR("Unsupported quant_mode %d or mask_mode %d", quantMode_, maskMode_);
        return false;
    }
    deviceInfo.aicCoreMaxNum = aicCoreNum_;
    deviceInfo.aivCoreMaxNum = aivCoreNum_;
    deviceInfo.aicCoreMinNum = 1;
    // BaseInfo序列长度为uint32, maxSeqlen未传(-1)时以0初始化, 后续从varlen张量推导
    baseInfo.querySeqSize = (maxSeqlenQ_ > 0) ? static_cast<uint32_t>(maxSeqlenQ_) : 0U;
    baseInfo.kvSeqSize = (maxSeqlenKv_ > 0) ? static_cast<uint32_t>(maxSeqlenKv_) : 0U;
    // MLA PA场景: q侧TND时按cu_seqlens_q(累积, B+1), cache_seqlens为每batch KV实际长度(B个元素, BY_BATCH模式)
    baseInfo.isCumulativeQuerySeq = layoutQ_ == "TND";
    baseInfo.isCumulativeKvSeq = false; // PA场景下cache_seqlens为每batch实际长度, 非累积

    // KV侧: cache_seqlens为必选输入, shape为(batchSize,)
    const bool hasCacheSeqlens = cacheSeqlens_ != nullptr && cacheSeqlens_->GetData() != nullptr;
    if (hasCacheSeqlens) {
        auto cacheSeqlens = GetTensorDataAsInt64(cacheSeqlens_, cacheSeqlens_->NumElements());
        // batch size 由 cacheSeqlens 实际长度推导(每batch一项), 与flmwkcc非量化版本一致
        batchSize_ = static_cast<int32_t>(cacheSeqlens.size());
        baseInfo.actualKvSeqSize.resize(batchSize_, baseInfo.kvSeqSize);
        for (int64_t i = 0; i < batchSize_; ++i) {
            if (cacheSeqlens[i] < 0 || (maxSeqlenKv_ >= 0 && cacheSeqlens[i] > maxSeqlenKv_)) {
                KERNEL_LOG_ERROR("cache_seqlens[%ld]=%ld must be non-negative and not exceed max_seqlen_kv=%d", i,
                                 cacheSeqlens[i], maxSeqlenKv_);
                return false;
            }
            // PA场景: cache_seqlens为每batch实际长度, 直接存入actualKvSeqSize和kvSeqSize
            baseInfo.actualKvSeqSize[i] = cacheSeqlens[i];
            baseInfo.kvSeqSize = std::max(static_cast<int64_t>(baseInfo.kvSeqSize), cacheSeqlens[i]);
        }
    } else if (batchSize_ > 0) {
        // 防御性检查，正常不会走到（aclnn 层已校验 cache_seqlens 必传）。
        baseInfo.actualKvSeqSize.resize(batchSize_, baseInfo.kvSeqSize);
        if (baseInfo.isCumulativeKvSeq) {
            for (int64_t i = 1; i < batchSize_; ++i) {
                baseInfo.actualKvSeqSize[i] += baseInfo.actualKvSeqSize[i - 1];
            }
        }
    }

    // Q侧: 与qfa接口metadata一致, 读取cu_seqlens_q/seqused_q tensor数据.
    // 先用maxSeqlenQ初始化, 再用tensor数据覆盖.
    if (batchSize_ > 0 && baseInfo.querySeqSize > 0) {
        baseInfo.actualQuerySeqSize.resize(batchSize_, baseInfo.querySeqSize);
        if (baseInfo.isCumulativeQuerySeq) {
            for (int64_t i = 1; i < batchSize_; ++i) {
                baseInfo.actualQuerySeqSize[i] += baseInfo.actualQuerySeqSize[i - 1];
            }
        }
    }
    std::vector<int64_t> cuSeqlensQData;
    if (baseInfo.isCumulativeQuerySeq && cuSeqlensQ_ != nullptr && cuSeqlensQ_->GetData() != nullptr) {
        cuSeqlensQData = GetTensorDataAsInt64(cuSeqlensQ_, cuSeqlensQ_->NumElements());
        const int32_t cuBatchSize = static_cast<int32_t>(cuSeqlensQData.size()) - 1;
        if (cuBatchSize != batchSize_ || cuSeqlensQData.empty() || cuSeqlensQData[0] != 0) {
            KERNEL_LOG_ERROR("cu_seqlens_q must start with 0 and contain B+1 elements, got %zu for B=%d",
                             cuSeqlensQData.size(), batchSize_);
            return false;
        }
        batchSize_ = cuBatchSize;
        baseInfo.actualQuerySeqSize.resize(batchSize_, baseInfo.querySeqSize);
        for (int64_t i = 0; i < batchSize_; ++i) {
            const int64_t seqLen = cuSeqlensQData[i + 1] - cuSeqlensQData[i];
            if (seqLen < 0 || seqLen > MAX_QUERY_SEQ_LEN || seqLen > maxSeqlenQ_) {
                KERNEL_LOG_ERROR("cu_seqlens_q must be non-decreasing and each Q length must not exceed max_seqlen_q, "
                                 "but batch %ld has length %ld (upper bound %ld)",
                                 i, seqLen, maxSeqlenQ_);
                return false;
            }
            baseInfo.actualQuerySeqSize[i] = cuSeqlensQData[i + 1];
            baseInfo.querySeqSize = std::max(static_cast<int64_t>(baseInfo.querySeqSize), seqLen);
        }
    }
    if (sequsedQ_ != nullptr && sequsedQ_->GetData() != nullptr) {
        auto sequsedQ = GetTensorDataAsInt64(sequsedQ_, sequsedQ_->NumElements());
        if (static_cast<int32_t>(sequsedQ.size()) != batchSize_) {
            KERNEL_LOG_ERROR("seqused_q must contain B elements, got %zu for B=%d", sequsedQ.size(), batchSize_);
            return false;
        }
        baseInfo.actualQuerySeqSize.resize(batchSize_, baseInfo.querySeqSize);
        for (int64_t i = 0; i < batchSize_; ++i) {
            if (sequsedQ[i] < 0 || sequsedQ[i] > MAX_QUERY_SEQ_LEN || (maxSeqlenQ_ >= 0 && sequsedQ[i] > maxSeqlenQ_)) {
                KERNEL_LOG_ERROR("seqused_q[%ld]=%ld must be in [0, 16] and not exceed max_seqlen_q=%d", i, sequsedQ[i],
                                 maxSeqlenQ_);
                return false;
            }
            if (!cuSeqlensQData.empty()) {
                const int64_t allocatedLen = cuSeqlensQData[i + 1] - cuSeqlensQData[i];
                if (sequsedQ[i] > allocatedLen) {
                    KERNEL_LOG_ERROR("seqused_q[%ld]=%ld must not exceed allocated Q length %ld", i, sequsedQ[i],
                                     allocatedLen);
                    return false;
                }
            }
            baseInfo.actualQuerySeqSize[i] = sequsedQ[i];
            if (baseInfo.isCumulativeQuerySeq && (i > 0)) {
                baseInfo.actualQuerySeqSize[i] += baseInfo.actualQuerySeqSize[i - 1];
            }
            baseInfo.querySeqSize = std::max(static_cast<int64_t>(baseInfo.querySeqSize), sequsedQ[i]);
        }
    }

    baseInfo.batchSize = batchSize_;
    baseInfo.queryHeadNum = numHeadsQ_;
    baseInfo.kvHeadNum = numHeadsKv_; // MLA固定KV_N=1
    baseInfo.headDimQk = headDimQk_;
    baseInfo.headDimV = headDimV_;
    // Plan full KV ranges in both modes. For mask_mode=3 the vector kernel
    // clips each Query row; existing FA/FD records still cover all KV tiles.
    baseInfo.attenMaskFlag = false;
    baseInfo.sparseMode = static_cast<uint32_t>(LoadBalance::SparseMode::DEFAULT_MASK);
    baseInfo.layoutQuery = ConvertToLayout(layoutQ_);
    // KV cache为PA布局, 分核侧统一按BSND处理
    baseInfo.layoutKv = ConvertToLayout("BSND");
    baseInfo.queryType = LoadBalance::DataType::BF16;
    baseInfo.kvType = LoadBalance::DataType::BF16;
    mBaseSize_ = qfmla_a16c4::kMRows;
    s2BaseSize_ = qfmla_a16c4::kKvTileRows;
    const uint64_t m = static_cast<uint64_t>(baseInfo.querySeqSize) * baseInfo.GetGroupSize();
    const auto schedule = qfmla_a16c4::CalcSchedule(
        baseInfo.batchSize, m, baseInfo.kvSeqSize, aicCoreNum_,
        qfmla_a16c4::IsFiaM12Profile(baseInfo.batchSize, baseInfo.querySeqSize, numHeadsQ_, baseInfo.kvSeqSize));
    aicCoreNum_ = static_cast<int32_t>(schedule.aic);
    aivCoreNum_ = static_cast<int32_t>(schedule.aic * qfmla_a16c4::kCvRatio);
    param.fdOn = schedule.fd;
    deviceInfo.aicCoreMaxNum = static_cast<uint32_t>(aicCoreNum_);
    deviceInfo.aivCoreMaxNum = static_cast<uint32_t>(aivCoreNum_);
    param.mBaseSize = mBaseSize_;
    param.s2BaseSize = s2BaseSize_;
    // 在实测的均匀负载（每个 batch M=96 行：8 个 query token × 12 个 query head）下，
    // 避免为每个请求执行一次 FlashDecode 的跨核同步。
    constexpr uint32_t RIGHT_DOWN_CAUSAL = static_cast<uint32_t>(LoadBalance::SparseMode::RIGHT_DOWN_CAUSAL);
    constexpr uint32_t DISABLE_SECTION_SPLIT = 0;
    const bool singleSection =
        (maskMode_ == RIGHT_DOWN_CAUSAL && UseSingleSectionForCausalDecode(baseInfo, aicCoreNum_)) ||
        UseSingleSectionForTndM12(baseInfo, aicCoreNum_) || UseSingleSectionForTndH96(baseInfo, aicCoreNum_);
    const int64_t groupedL2 = singleSection ? DISABLE_SECTION_SPLIT : H96GroupedL2Byte(baseInfo, aicCoreNum_);
    param.l2Byte = singleSection ? DISABLE_SECTION_SPLIT : (groupedL2 > 0 ? groupedL2 : L2_CACHE_BYTES);
    // MLA的M轴为GS1合轴(n2=1, g=numHeadsQ), 与FA kernel的M轴遍历方式一致
    param.kernelSplitMode = LoadBalance::KernelSplitMode::BN2_S1G_S2;

    // Preserve the existing Q-length requirement. Zero KV length is handled by
    // the shared scheduler and output initialization, as in QuantFlashAttn.
    if (baseInfo.querySeqSize == 0U) {
        KERNEL_LOG_ERROR("invalid Q seq size, querySeqSize: %u, need seqused_q/cu_seqlens_q or max_seqlen_q",
                         baseInfo.querySeqSize);
        return false;
    }

    needInitOutput_ = CheckNeedInitOutput();
    return true;
}

bool MixedQuantFlashMlaMetadataCpuKernel::BalanceSchedule(SectionStreamKResult& splitRes)
{
    auto ret = LoadBalance::SectionStreamK::Compute(deviceInfo, baseInfo, param, splitRes) ==
               LoadBalance::SECTION_STREAM_K_SUCCESS;
    if (!ret || quantMode_ != qfmla_a16c4::kQuantMode || splitRes.sectionNum != 1 || batchSize_ != 1 ||
        maskMode_ != 0 || needInitOutput_ || baseInfo.actualQuerySeqSize.size() != 1 ||
        baseInfo.actualKvSeqSize.size() != 1 || baseInfo.kvHeadNum != 1) {
        return ret;
    }
    const uint64_t m = static_cast<uint64_t>(baseInfo.actualQuerySeqSize[0]) * baseInfo.GetGroupSize();
    const uint32_t cores = static_cast<uint32_t>(aicCoreNum_);
    if (m % mBaseSize_ || m < 2U * mBaseSize_ || m / mBaseSize_ > cores) {
        return ret;
    }
    const auto mTiles = static_cast<uint32_t>(m / mBaseSize_);
    const uint32_t groups = cores / mTiles;
    const auto tiles = qfmla_a16c4::CeilDiv(baseInfo.actualKvSeqSize[0], s2BaseSize_);
    auto& fa = splitRes.sectionFaResult[0];
    auto& fd = splitRes.sectionFdResult[0];
    if (cores % mTiles || groups < 2U || tiles < groups || fa.usedCoreNum != cores || fd.usedVecNum == 0) {
        return ret;
    }
    uint64_t previousPartials = 0;
    for (uint32_t mi = 0; mi < mTiles; ++mi) {
        if (fd.bNIdx[mi] != 0 || fd.mIdx[mi] != mi || fd.s2SplitNum[mi] < 2) {
            return ret;
        }
        previousPartials += fd.s2SplitNum[mi];
    }
    if (previousPartials <= cores) {
        return ret;
    }
    // Each AIC emits exactly one partial. Its contiguous KV interval is nonempty;
    // adjacent intervals meet at their endpoints, including transitions between M tiles.
    for (uint32_t mi = 0; mi < mTiles; ++mi) {
        fd.workspaceIdx[mi] = mi * groups;
        fd.s2SplitNum[mi] = groups;
        for (uint32_t g = 0; g < groups; ++g) {
            const auto i = mi * groups + g;
            const bool tileEnd = g + 1 == groups;
            const bool allEnd = tileEnd && mi + 1 == mTiles;
            fa.bNEnd[i] = allEnd ? 1 : 0;
            fa.mEnd[i] = allEnd ? 0 : mi + static_cast<uint32_t>(tileEnd);
            fa.s2End[i] = tileEnd ? 0 : static_cast<uint32_t>((g + 1) * tiles / groups);
            fa.firstFdDataWorkspaceIdx[i] = i;
        }
    }
    // Preserve row ownership. GenMetaData may subsequently distribute the same rows over idle AIVs.
    return ret;
}

bool MixedQuantFlashMlaMetadataCpuKernel::CheckNeedInitOutput()
{
    // 与qfa接口metadata一致, 读取Q侧和KV侧tensor数据判断是否需要init输出.
    // QFMLA PA场景: KV侧用cache_seqlens(等价于qfa的seqused_kv).
    const bool hasCuQ = cuSeqlensQ_ != nullptr && cuSeqlensQ_->GetData() != nullptr;
    const bool hasSeqQ = sequsedQ_ != nullptr && sequsedQ_->GetData() != nullptr;
    const bool hasCacheSeqlens = cacheSeqlens_ != nullptr && cacheSeqlens_->GetData() != nullptr;
    const uint32_t bSize = static_cast<uint32_t>(batchSize_);
    const bool hasVarlen = hasCuQ || hasSeqQ || hasCacheSeqlens;
    if (!hasVarlen || bSize == 0) {
        return maskMode_ == 3 && baseInfo.querySeqSize > baseInfo.kvSeqSize;
    }
    std::vector<int64_t> cuSeqlensQ;
    std::vector<int64_t> seqUsedQ;
    std::vector<int64_t> cacheSeqlens;
    if (hasCuQ) {
        cuSeqlensQ = GetTensorDataAsInt64(cuSeqlensQ_, bSize + 1);
    }
    if (hasSeqQ) {
        seqUsedQ = GetTensorDataAsInt64(sequsedQ_, bSize);
    }
    if (hasCacheSeqlens) {
        cacheSeqlens = GetTensorDataAsInt64(cacheSeqlens_, bSize);
    }
    for (uint32_t bIdx = 0; bIdx < bSize; ++bIdx) {
        // Q侧: TND按cu_seqlens_q差分，BNSD/BSND无cu_seqlens_q,
        // 每个batch按padded S1(querySeqSize)整块分配，分配长度即querySeqSize
        int64_t qAllocLen =
            hasCuQ ? cuSeqlensQ[bIdx + 1] - cuSeqlensQ[bIdx] : static_cast<int64_t>(baseInfo.querySeqSize);
        if (qAllocLen == 0) {
            return true;
        }
        // Q侧: seqused_q为0, 或小于分配长度 → 输出存在padding行, 需要清零
        int64_t qUsedLen = hasSeqQ ? seqUsedQ[bIdx] : qAllocLen;
        if (qUsedLen == 0) {
            return true;
        }
        if (qAllocLen > 0 && qUsedLen < qAllocLen) {
            return true;
        }
        // KV侧: cache_seqlens为每batch实际长度(PA场景), 为0 → 该batch无有效kv, 输出应全0
        int64_t kvLen = hasCacheSeqlens ? cacheSeqlens[bIdx] : static_cast<int64_t>(baseInfo.kvSeqSize);
        if (kvLen == 0) {
            return true;
        }
        // CAUSAL下单batch q > kv → 产生全mask行, 输出应为0
        if (maskMode_ == 3 && qUsedLen > kvLen) {
            return true;
        }
    }
    return false;
}

void MixedQuantFlashMlaMetadataCpuKernel::GetMetadataRowInfo(int32_t& dimNum, int64_t& rowSize)
{
    dimNum = static_cast<int32_t>(metadataDimNum_);
    rowSize = metadataRowSize_;
    if (dimNum <= 0 || rowSize <= 0) {
        auto metadataShape = metaData_ == nullptr ? nullptr : metaData_->GetTensorShape();
        if (metadataShape != nullptr && metadataShape->GetDims() >= 1) {
            dimNum = metadataShape->GetDims();
            rowSize = dimNum >= 2 ? metadataShape->GetDimSize(1) : metadataShape->GetDimSize(0);
        }
    }
}

bool MixedQuantFlashMlaMetadataCpuKernel::UsePairSchedule() const
{
    using namespace qfmla_a16c4;
    constexpr uint32_t kvLen = kPairPages * kKvTileRows;
    if (quantMode_ != kQuantMode || (maskMode_ != 0 && maskMode_ != 3) || needInitOutput_ ||
        baseInfo.layoutQuery != LoadBalance::Layout::TND || batchSize_ != kPairBatches || numHeadsQ_ != kPairQHeads ||
        numHeadsKv_ != 1U || headDimQk_ != kQkDim || headDimV_ != kValueDim || maxSeqlenQ_ != kPairQRows ||
        maxSeqlenKv_ != kvLen || aicCoreNum_ != kPairAicCount || aivCoreNum_ != kPairAicCount * kCvRatio ||
        !param.fdOn || cuSeqlensQ_ == nullptr || cuSeqlensQ_->GetData() == nullptr ||
        (sequsedQ_ != nullptr && sequsedQ_->GetData() != nullptr) ||
        baseInfo.actualQuerySeqSize.size() != kPairBatches || baseInfo.actualKvSeqSize.size() != kPairBatches) {
        return false;
    }
    for (uint32_t b = 0; b < kPairBatches; ++b) {
        if (baseInfo.actualQuerySeqSize[b] != (b + 1U) * kPairQRows || baseInfo.actualKvSeqSize[b] != kvLen) {
            return false;
        }
    }
    return true;
}

bool MixedQuantFlashMlaMetadataCpuKernel::GenPairMetaData()
{
    using namespace qfmla_a16c4;
    if (metaData_ == nullptr || metaData_->GetData() == nullptr) {
        return false;
    }
    int32_t dimNum = 0;
    int64_t rowSize = 0;
    GetMetadataRowInfo(dimNum, rowSize);
    if ((dimNum > 0 && dimNum != METADATA_DIM_NUM) ||
        (rowSize > 0 && rowSize < static_cast<int64_t>(MetadataRowWords(1, aicCoreNum_, aivCoreNum_)))) {
        return false;
    }
    detail::FaMetaData metadata(aicCoreNum_, aivCoreNum_, 1, metaData_->GetData());
    metadata.Clear();
    metadata.SetHeadMedata(kSectionIndex, 1);
    metadata.SetHeadMedata(kFdEnabledIndex, 1);
    metadata.SetHeadMedata(kMIndex, kMRows);
    metadata.SetHeadMedata(kSIndex, kKvTileRows);
    metadata.SetHeadMedata(kAicIndex, aicCoreNum_);
    metadata.SetHeadMedata(kAivIndex, aivCoreNum_);
    metadata.SetHeadMedata(kVersionIndex, kMetadataVersion);
    metadata.SetHeadMedata(kPairScheduleIndex, kPairScheduleMagic);

    uint32_t lane = 0;
    for (uint32_t t = 0; t < kPairBatches - kPairAicCount; ++t) {
        for (uint32_t m = 0; m < 2U; ++m) {
            const uint32_t lanes = m == 0U ? 9U : 5U;
            const uint32_t slot = 2U * kPairSplits * t + m * kPairSplits;
            uint32_t start = 0;
            for (uint32_t i = 0; i < lanes; ++i, ++lane) {
                const uint32_t rows = m == 0U ? (i == 8U ? 8U : 7U) : (i < 2U ? 7U : 6U);
                metadata.SetFdMetadata(0, lane, optiling::FD_BN_IDX_INDEX, kPairAicCount + t);
                metadata.SetFdMetadata(0, lane, optiling::FD_M_IDX_INDEX, m);
                metadata.SetFdMetadata(0, lane, optiling::FD_WORKSPACE_IDX_INDEX, slot);
                metadata.SetFdMetadata(0, lane, optiling::FD_WORKSPACE_NUM_INDEX, kPairSplits);
                metadata.SetFdMetadata(0, lane, optiling::FD_M_START_INDEX, start);
                metadata.SetFdMetadata(0, lane, optiling::FD_M_NUM_INDEX, rows);
                start += rows;
            }
        }
    }
    return true;
}

bool MixedQuantFlashMlaMetadataCpuKernel::GenMetaData(SectionStreamKResult& splitRes)
{
    if (metaData_ == nullptr || metaData_->GetData() == nullptr) {
        KERNEL_LOG_ERROR("metadata is empty");
        return false;
    }
    uint32_t sectionNum = splitRes.sectionNum;
    int32_t dimNum = 0;
    int64_t rowSize = 0;
    GetMetadataRowInfo(dimNum, rowSize);
    if (dimNum > 0 && dimNum != METADATA_DIM_NUM) {
        KERNEL_LOG_ERROR("metadata must be 2D, but got %dD", dimNum);
        return false;
    }
    const int64_t requiredSize = qfmla_a16c4::MetadataRowWords(sectionNum, aicCoreNum_, aivCoreNum_);
    if (rowSize > 0 && rowSize < requiredSize) {
        KERNEL_LOG_ERROR("metadata row size %ld is smaller than required %ld "
                         "(sectionNum %u, aic %d, aiv %d)",
                         rowSize, requiredSize, sectionNum, aicCoreNum_, aivCoreNum_);
        return false;
    }

    detail::FaMetaData faMetadata(static_cast<uint32_t>(aicCoreNum_), static_cast<uint32_t>(aivCoreNum_), sectionNum,
                                  metaData_->GetData());
    faMetadata.Clear();
    faMetadata.SetHeadMedata(optiling::HEAD_SECTION_NUM_INDEX, sectionNum);
    if (quantMode_ == qfmla_a16c4::kQuantMode) {
        faMetadata.SetHeadMedata(qfmla_a16c4::kVersionIndex, qfmla_a16c4::kMetadataVersion);
    }

    faMetadata.SetHeadMedata(optiling::HEAD_IS_FD_INDEX, 0);
    for (uint32_t sectionId = 0; sectionId < sectionNum; ++sectionId) {
        auto fdSplitRes = splitRes.sectionFdResult[sectionId];
        if (fdSplitRes.usedVecNum > 0) {
            faMetadata.SetHeadMedata(optiling::HEAD_IS_FD_INDEX, 1);
        }
    }

    faMetadata.SetHeadMedata(optiling::HEAD_M_BASE_SIZE_INDEX, mBaseSize_);
    faMetadata.SetHeadMedata(optiling::HEAD_S2_BASE_SIZE_INDEX, s2BaseSize_);
    faMetadata.SetHeadMedata(optiling::HEAD_AIC_NUM_INDEX, static_cast<uint32_t>(aicCoreNum_));
    faMetadata.SetHeadMedata(optiling::HEAD_AIV_NUM_INDEX, static_cast<uint32_t>(aivCoreNum_));

    for (uint32_t sectionId = 0; sectionId < sectionNum; ++sectionId) {
        auto faSplitRes = splitRes.sectionFaResult[sectionId];
        for (uint32_t i = 0; i < faSplitRes.usedCoreNum; ++i) {
            if (i > 0) {
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_BN_START_INDEX, faSplitRes.bNEnd[i - 1]);
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_M_START_INDEX, faSplitRes.mEnd[i - 1]);
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_S2_START_INDEX, faSplitRes.s2End[i - 1]);
            } else if (sectionId > 0) {
                auto preFaSplitRes = splitRes.sectionFaResult[sectionId - 1];
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_BN_START_INDEX,
                                         preFaSplitRes.bNEnd[preFaSplitRes.usedCoreNum - 1]);
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_M_START_INDEX,
                                         preFaSplitRes.mEnd[preFaSplitRes.usedCoreNum - 1]);
                faMetadata.SetFaMetadata(sectionId, i, optiling::FA_S2_START_INDEX,
                                         preFaSplitRes.s2End[preFaSplitRes.usedCoreNum - 1]);
            }
            faMetadata.SetFaMetadata(sectionId, i, optiling::FA_BN_END_INDEX, faSplitRes.bNEnd[i]);
            faMetadata.SetFaMetadata(sectionId, i, optiling::FA_M_END_INDEX, faSplitRes.mEnd[i]);
            faMetadata.SetFaMetadata(sectionId, i, optiling::FA_S2_END_INDEX, faSplitRes.s2End[i]);
            faMetadata.SetFaMetadata(sectionId, i, optiling::FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX,
                                     faSplitRes.firstFdDataWorkspaceIdx[i]);
        }

        auto fdSplitRes = splitRes.sectionFdResult[sectionId];
        // Try an equal row grain only if the estimated longest reduction becomes shorter.
        if (quantMode_ == qfmla_a16c4::kQuantMode && fdSplitRes.usedVecNum > 1U &&
            fdSplitRes.usedVecNum < static_cast<uint32_t>(aivCoreNum_)) {
            std::vector<uint32_t> rows(fdSplitRes.bNIdx.size(), 0U);
            uint64_t oldPeak = 0;
            uint32_t longest = 0;
            for (uint32_t i = 0; i < fdSplitRes.usedVecNum; ++i) {
                const uint32_t task = fdSplitRes.taskIdx[i];
                rows[task] += fdSplitRes.mLen[i];
                longest = std::max(longest, rows[task]);
                oldPeak = std::max(oldPeak, static_cast<uint64_t>(fdSplitRes.mLen[i]) * fdSplitRes.s2SplitNum[task]);
            }
            for (uint32_t grain = 1; grain <= longest; ++grain) {
                uint32_t lanes = 0;
                uint64_t peak = 0;
                for (uint32_t task = 0; task < rows.size(); ++task) {
                    lanes += (rows[task] + grain - 1U) / grain;
                    peak = std::max(peak,
                                    static_cast<uint64_t>(std::min(rows[task], grain)) * fdSplitRes.s2SplitNum[task]);
                }
                if (lanes > static_cast<uint32_t>(aivCoreNum_)) {
                    continue;
                }
                if (peak < oldPeak) {
                    uint32_t lane = 0;
                    for (uint32_t task = 0; task < rows.size(); ++task) {
                        for (uint32_t row = 0; row < rows[task]; row += grain, ++lane) {
                            fdSplitRes.taskIdx[lane] = task;
                            fdSplitRes.mStart[lane] = row;
                            fdSplitRes.mLen[lane] = std::min(grain, rows[task] - row);
                        }
                    }
                    fdSplitRes.usedVecNum = lanes;
                }
                break;
            }
        }
        for (uint32_t i = 0; i < fdSplitRes.usedVecNum; ++i) {
            uint32_t curTaskIdx = fdSplitRes.taskIdx[i];
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_BN_IDX_INDEX, fdSplitRes.bNIdx[curTaskIdx]);
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_M_IDX_INDEX, fdSplitRes.mIdx[curTaskIdx]);
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_WORKSPACE_IDX_INDEX,
                                     fdSplitRes.workspaceIdx[curTaskIdx]);
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_WORKSPACE_NUM_INDEX, fdSplitRes.s2SplitNum[curTaskIdx]);
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_M_START_INDEX, fdSplitRes.mStart[i]);
            faMetadata.SetFdMetadata(sectionId, i, optiling::FD_M_NUM_INDEX, fdSplitRes.mLen[i]);
        }
    }
    faMetadata.SetHeadMedata(optiling::HEAD_NEED_INIT_OUTPUT_INDEX, needInitOutput_ ? 1U : 0U);
    return true;
}

namespace {
static const char* kernelType = "MixedQuantFlashMlaMetadata";
REGISTER_CPU_KERNEL(kernelType, MixedQuantFlashMlaMetadataCpuKernel);
} // namespace

} // namespace aicpu
