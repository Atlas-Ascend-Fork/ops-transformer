/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "qfmla_checker.h"
#include "../qfmla_tiling_info.h"
#include "../qfmla_tiling_info_parser.h"
#include "err/ops_err.h"
#include "log/error_code.h"
#include "log/log.h"
#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

// RegisterCheckers - 注册所有 checker
// 新增 checker 时在此方法中添加: checkers_.push_back(std::make_unique<XxxChecker>());
void QfmlaChecker::RegisterCheckers()
{
    checkers_.push_back(std::make_unique<CommonChecker>());
    checkers_.push_back(std::make_unique<QuantChecker>());
    checkers_.push_back(std::make_unique<MaskChecker>());
    checkers_.push_back(std::make_unique<SeqLenChecker>());
    checkers_.push_back(std::make_unique<PagedAttentionChecker>());
    checkers_.push_back(std::make_unique<SoftmaxLSEChecker>());
    checkers_.push_back(std::make_unique<MetadataChecker>());
}

ge::graphStatus QfmlaChecker::Init(const QfmlaTilingInfo& qfmlaInfo)
{
    (void)qfmlaInfo;
    RegisterCheckers();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaChecker::RunCheck(const CheckMethod& method, const QfmlaTilingInfo& qfmlaInfo)
{
    for (const auto& checker : checkers_) {
        if (ge::GRAPH_SUCCESS != method(checker.get(), qfmlaInfo)) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaChecker::Process(const QfmlaTilingInfo& qfmlaInfo)
{
    // 按文档参数组校验顺序执行:
    //   1. CheckSinglePara — 每个参数的 dtype/format/shape/dim 单参数校验
    //   2. CheckParaExistence — 必选/可选参数存在性校验
    //   3. CheckFeature — 特性交叉校验 (轴校验, layout关系, 非连续等)
    //   4. CheckMultiPara — 一致性校验 (dtype一致, shape匹配等)
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckSinglePara(info); },
                 qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckParaExistence(info); },
                 qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckFeature(info); }, qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckMultiPara(info); }, qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaBaseChecker::CheckTensorContiguous(const gert::Shape& inputShape, const gert::Stride* strides,
                                                        int32_t& index) const
{
    if (strides == nullptr || strides->GetDimNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    const int32_t tensorDimNum = static_cast<int32_t>(inputShape.GetDimNum());
    if (tensorDimNum == 0 || tensorDimNum == 1) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t preStride = 1;
    for (index = tensorDimNum - 1; index >= 0; index--) {
        if (inputShape.GetDim(index) == 1) {
            continue;
        }
        if (preStride != strides->GetStride(index)) {
            return ge::GRAPH_FAILED;
        }
        preStride *= inputShape.GetDim(index);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaBaseChecker::CheckFormatSupport(const gert::CompileTimeTensorDesc* desc, const char* name) const
{
    if (desc != nullptr) {
        auto format = desc->GetOriginFormat();
        OP_CHECK_IF(format != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT("MixedQuantFlashMla", name,
                                               ge::TypeUtils::FormatToSerialString(format).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus MaskChecker::CheckSingleParaMaskMode(const QfmlaTilingInfo& qfmlaInfo)
{
    // mask_mode: 仅支持 0 (NO_MASK) / 3 (CAUSAL)
    OP_CHECK_IF(
        qfmlaInfo.maskMode != QFMLA_MASK_MODE_NO_MASK && qfmlaInfo.maskMode != QFMLA_MASK_MODE_CAUSAL,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "mask_mode", std::to_string(qfmlaInfo.maskMode).c_str(),
                                              "mask_mode must be 0 (NO_MASK) or 3 (CAUSAL)"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckSingleParaAttnMask(const QfmlaTilingInfo& qfmlaInfo)
{
    if (!qfmlaInfo.attnMaskFlag) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(qfmlaInfo.attnMaskFlag,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, ATTN_MASK_NAME, "provided",
                                                      "A16C4 requires attn_mask=None"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaMaskMode(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaAttnMask(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara — mask_mode 与 attn_mask 存在性关系
// ============================================================================

ge::graphStatus MaskChecker::CheckMaskModeAttnMaskConsistency(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // Causal masking is computed from the sequence lengths on device.
    OP_CHECK_IF(
        qfmlaInfo.attnMaskFlag,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, ATTN_MASK_NAME, "provided", "A16C4 requires attn_mask=None"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckMaskModeAttnMaskConsistency(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus SeqLenChecker::CheckSingleParaSequsedQ(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.seqUsedQFlag) {
        return ge::GRAPH_SUCCESS; // 可选参数，存在性由 CheckFeature 负责
    }
    // dtype: int32
    const auto sequsedDtype = qfmlaInfo.opParamInfo.sequsedQ.desc->GetDataType();
    OP_CHECK_IF(sequsedDtype != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, SEQUSED_Q_NAME,
                                                      ge::TypeUtils::DataTypeToSerialString(sequsedDtype).c_str(),
                                                      "The dtype of seqused_q must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.sequsedQ.desc, SEQUSED_Q_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B,)
    const auto& shape = qfmlaInfo.opParamInfo.sequsedQ.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, SEQUSED_Q_NAME, ToString(shape).c_str(),
                                                      "The shape of seqused_q must be (B,)"),
                return ge::GRAPH_FAILED);
    const auto* seqTensor = qfmlaInfo.opParamInfo.sequsedQ.tensor;
    const int32_t* seqData = (seqTensor != nullptr) ? seqTensor->GetData<int32_t>() : nullptr;
    if (seqData != nullptr) {
        const int32_t* cuData = nullptr;
        const auto* cuShape = qfmlaInfo.opParamInfo.cuSeqlensQ.shape;
        const auto* cuTensor = qfmlaInfo.opParamInfo.cuSeqlensQ.tensor;
        if (cuShape != nullptr && cuTensor != nullptr && cuShape->GetStorageShape().GetDimNum() == 1 &&
            static_cast<int64_t>(cuShape->GetStorageShape().GetDim(0)) == qfmlaInfo.bSize + 1) {
            cuData = cuTensor->GetData<int32_t>();
        }
        for (int64_t i = 0; i < qfmlaInfo.bSize; ++i) {
            const int64_t used = seqData[i];
            OP_CHECK_IF(
                used < 0 || used > qfmla_a16c4::kMaxQueryLen || (qfmlaInfo.maxSeqQ >= 1 && used > qfmlaInfo.maxSeqQ),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, SEQUSED_Q_NAME, std::to_string(used).c_str(),
                                                      "seqused_q must be in [0, 16] and not exceed max_seqlen_q"),
                return ge::GRAPH_FAILED);
            if (cuData != nullptr) {
                const int64_t allocatedLen = static_cast<int64_t>(cuData[i + 1]) - static_cast<int64_t>(cuData[i]);
                OP_CHECK_IF(allocatedLen < 0 || used > allocatedLen,
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, SEQUSED_Q_NAME, std::to_string(used).c_str(),
                                                                  "seqused_q must not exceed allocated Q length"),
                            return ge::GRAPH_FAILED);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaCuSeqlensQ(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.cuSeqLenQFlag) {
        return ge::GRAPH_SUCCESS;
    }
    // dtype: int32
    const auto cuSeqDtype = qfmlaInfo.opParamInfo.cuSeqlensQ.desc->GetDataType();
    OP_CHECK_IF(cuSeqDtype != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, CU_SEQLENS_Q_NAME,
                                                      ge::TypeUtils::DataTypeToSerialString(cuSeqDtype).c_str(),
                                                      "The dtype of cu_seqlens_q must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.cuSeqlensQ.desc, CU_SEQLENS_Q_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B+1,)
    const auto& shape = qfmlaInfo.opParamInfo.cuSeqlensQ.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize + 1,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, ToString(shape).c_str(),
                                                      "The shape of cu_seqlens_q must be (B+1,)"),
                return ge::GRAPH_FAILED);
    // TND 下 cu_seqlens_q 首项为 0、末项等于 q 的第 0 维 T，且非递减、各段长度不超过 max_seqlen_q。
    const auto* cuTensor = qfmlaInfo.opParamInfo.cuSeqlensQ.tensor;
    if (cuTensor != nullptr) {
        const int32_t* data = cuTensor->GetData<int32_t>();
        if (data != nullptr) {
            const int64_t numElems = shape.GetDim(0);
            const int64_t lastCuSeqLen = data[numElems - 1];
            OP_CHECK_IF(lastCuSeqLen != qfmlaInfo.qTSize,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName, CU_SEQLENS_Q_NAME, std::to_string(lastCuSeqLen).c_str(),
                            "The last element of cu_seqlens_q must equal T (the first dimension of q)"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                data[0] != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, std::to_string(data[0]).c_str(),
                                                      "The first element of cu_seqlens_q must be 0"),
                return ge::GRAPH_FAILED);
            for (int64_t i = 1; i < numElems; ++i) {
                const int64_t seqLen = static_cast<int64_t>(data[i]) - static_cast<int64_t>(data[i - 1]);
                OP_CHECK_IF(seqLen < 0 || seqLen > qfmla_a16c4::kMaxQueryLen ||
                                (qfmlaInfo.maxSeqQ >= 1 && seqLen > qfmlaInfo.maxSeqQ),
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                opName, CU_SEQLENS_Q_NAME, std::to_string(seqLen).c_str(),
                                "cu_seqlens_q must be non-decreasing and each Q length must not exceed "
                                "max_seqlen_q"),
                            return ge::GRAPH_FAILED);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenQ(const QfmlaTilingInfo& qfmlaInfo)
{
    OP_CHECK_IF(qfmlaInfo.maxSeqQ < 1 || qfmlaInfo.maxSeqQ > qfmla_a16c4::kMaxQueryLen,
                OP_LOGE(qfmlaInfo.opName, "A16C4 max_seqlen_q must be in [1, %u]", qfmla_a16c4::kMaxQueryLen),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenKv(const QfmlaTilingInfo& qfmlaInfo)
{
    const int64_t capacity = qfmlaInfo.maxBlockNumPerBatch * qfmla_a16c4::kPageRows;
    OP_CHECK_IF(qfmlaInfo.maxSeqKv < 1 || qfmlaInfo.maxSeqKv > capacity,
                OP_LOGE(qfmlaInfo.opName, "A16C4 max_seqlen_kv must be in [1, %lld] (page table capacity)",
                        static_cast<long long>(capacity)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaSequsedQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaCuSeqlensQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaMaxSeqlenQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaMaxSeqlenKv(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — cu_seqlens_q 与 layout 关系
// ============================================================================

ge::graphStatus SeqLenChecker::CheckCuSeqlensLayoutConsistency(const QfmlaTilingInfo& qfmlaInfo)
{
    OP_CHECK_IF(!qfmlaInfo.cuSeqLenQFlag,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, CU_SEQLENS_Q_NAME, "provided",
                                                      "When layout_q is TND, cu_seqlens_q must be provided"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckCuSeqlensLayoutConsistency(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus PagedAttentionChecker::CheckSingleParaBlockTable(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // dtype: int32
    OP_CHECK_IF(qfmlaInfo.opParamInfo.blockTable.desc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, BLOCK_TABLE_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.blockTable.desc->GetDataType()).c_str(),
                    "The dtype of block_table must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.blockTable.desc, BLOCK_TABLE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B, Bn)
    const auto& shape = qfmlaInfo.opParamInfo.blockTable.shape->GetStorageShape();
    OP_CHECK_IF(
        shape.GetDimNum() != 2 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                                              "The shape of block_table must be (B, Bn), B must match q batch size"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(shape.GetDim(1) <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                                                      "The dim1 of block_table must be greater than 0"),
                return ge::GRAPH_FAILED);
    // dim1 (Bn) must match maxBlockNumPerBatch
    OP_CHECK_IF(static_cast<int64_t>(shape.GetDim(1)) != qfmlaInfo.maxBlockNumPerBatch,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                    ("The dim1 of block_table must be " + std::to_string(qfmlaInfo.maxBlockNumPerBatch) +
                     " (Bn, maxBlockNumPerBatch)")
                        .c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckSingleParaCacheSeqlens(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    const auto cacheSeqDtype = qfmlaInfo.opParamInfo.cacheSeqlens.desc->GetDataType();
    OP_CHECK_IF(cacheSeqDtype != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, CACHE_SEQLENS_NAME,
                                                      ge::TypeUtils::DataTypeToSerialString(cacheSeqDtype).c_str(),
                                                      "The dtype of cache_seqlens must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.cacheSeqlens.desc, CACHE_SEQLENS_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B,)
    const auto& shape = qfmlaInfo.opParamInfo.cacheSeqlens.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, CACHE_SEQLENS_NAME, ToString(shape).c_str(),
                                                      "The shape of cache_seqlens must be (B,)"),
                return ge::GRAPH_FAILED);
    const auto* cacheTensor = qfmlaInfo.opParamInfo.cacheSeqlens.tensor;
    const int32_t* cacheData = (cacheTensor != nullptr) ? cacheTensor->GetData<int32_t>() : nullptr;
    if (cacheData != nullptr) {
        const int64_t capacity = qfmlaInfo.maxBlockNumPerBatch * qfmla_a16c4::kPageRows;
        for (int64_t i = 0; i < qfmlaInfo.bSize; ++i) {
            const int64_t kvLen = cacheData[i];
            OP_CHECK_IF(kvLen < 0 || kvLen > capacity || (qfmlaInfo.maxSeqKv >= 1 && kvLen > qfmlaInfo.maxSeqKv),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName, CACHE_SEQLENS_NAME, std::to_string(kvLen).c_str(),
                            "cache_seqlens must be non-negative and not exceed max_seqlen_kv and "
                            "page table capacity"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckBlockSize(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    OP_CHECK_IF(qfmlaInfo.totalBlockNum <= 0, OP_LOGE(opName, "A16C4 requires positive page count"),
                return ge::GRAPH_FAILED);
    constexpr int64_t MLA_BLOCK_SIZE = 128;
    OP_CHECK_IF(
        qfmlaInfo.blockSize != MLA_BLOCK_SIZE,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, K_CACHE_NAME, std::to_string(qfmlaInfo.blockSize).c_str(),
            "The block_size (derived from k_cache shape) must be 128, but got " + std::to_string(qfmlaInfo.blockSize)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaBlockTable(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaCacheSeqlens(qfmlaInfo) != ge::GRAPH_SUCCESS || CheckBlockSize(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — k_cache 非连续 Tensor 支持校验
// ============================================================================

ge::graphStatus PagedAttentionChecker::CheckNonContiguousSupport(const QfmlaTilingInfo& qfmlaInfo)
{
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    // PA 场景: block_table 必须不为空 (parser 已检查必选参数存在性)
    // k_cache 非连续校验
    if (CheckNonContiguousSupport(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus SoftmaxLSEChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    const auto* desc = qfmlaInfo.opParamInfo.softmaxLse.desc;
    if (desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        desc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(qfmlaInfo.opName, SOFTMAX_LSE_NAME,
                                              ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                              "The dtype of softmax_lse must be float32"),
        return ge::GRAPH_FAILED);
    if (CheckFormatSupport(desc, SOFTMAX_LSE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SoftmaxLSEChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    const auto* shape = qfmlaInfo.opParamInfo.softmaxLse.shape;
    if (qfmlaInfo.returnSoftmaxLse) {
        OP_CHECK_IF(shape == nullptr,
                    OP_LOGE(qfmlaInfo.opName, "When return_softmax_lse is True, softmax_lse must be provided"),
                    return ge::GRAPH_FAILED);
        const auto& lseShape = shape->GetStorageShape();
        OP_CHECK_IF(lseShape.GetDimNum() != 2 || static_cast<int64_t>(lseShape.GetDim(0)) != qfmlaInfo.n1Size ||
                        static_cast<int64_t>(lseShape.GetDim(1)) != qfmlaInfo.qTSize,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        qfmlaInfo.opName, SOFTMAX_LSE_NAME, ToString(lseShape).c_str(),
                        "When return_softmax_lse is True and layout_q is TND, softmax_lse shape must be (Q_N, Q_T)"),
                    return ge::GRAPH_FAILED);
    } else if (shape != nullptr) {
        const auto& lseShape = shape->GetStorageShape();
        OP_CHECK_IF(
            lseShape.GetShapeSize() != 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(qfmlaInfo.opName, SOFTMAX_LSE_NAME, ToString(lseShape).c_str(),
                                                  "When return_softmax_lse is False, softmax_lse must be empty"),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

using namespace ge;

// ============================================================================
// SinglePara — metadata dtype/format/shape 校验
// ============================================================================

ge::graphStatus MetadataChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // metadata 传入时校验 dtype=int32
    if (qfmlaInfo.opParamInfo.metadata.desc != nullptr) {
        OP_CHECK_IF(
            qfmlaInfo.opParamInfo.metadata.desc->GetDataType() != ge::DT_INT32,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName, METADATA_NAME,
                ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.metadata.desc->GetDataType()).c_str(),
                "The dtype of metadata must be int32"),
            return ge::GRAPH_FAILED);

        // format: ND
        if (CheckFormatSupport(qfmlaInfo.opParamInfo.metadata.desc, METADATA_NAME) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        // metadata 必须为 2D: (2, max_schedule_size)
        // dim0=2: 第一维存 AICore 调度数据, 第二维存 AIVCore 调度数据
        // dim1=max_schedule_size: 由 mixed_quant_flash_mla_metadata 动态计算, 必须 > 0
        const auto& metaShape = qfmlaInfo.opParamInfo.metadata.shape->GetStorageShape();
        OP_CHECK_IF(metaShape.GetDimNum() != 2,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName, METADATA_NAME, (std::to_string(metaShape.GetDimNum()) + "D").c_str(),
                        "The shape dim of metadata must be 2D (2, max_schedule_size)"),
                    return ge::GRAPH_FAILED);

        // dim0 必须为 2 (AICore + AIVCore)
        OP_CHECK_IF(metaShape.GetDim(0) != qfmla_a16c4::kMetadataRows,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, METADATA_NAME, ("[" + std::to_string(metaShape.GetDim(0)) + ", ...]").c_str(),
                        "The dim0 of metadata must be 2 (AICore + AIVCore)"),
                    return ge::GRAPH_FAILED);

        // dim1 (max_schedule_size) 必须 > 0
        OP_CHECK_IF(metaShape.GetDim(1) <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, METADATA_NAME, ("[..., " + std::to_string(metaShape.GetDim(1)) + "]").c_str(),
                        "The dim1 (max_schedule_size) of metadata must be greater than 0"),
                    return ge::GRAPH_FAILED);

        const uint64_t m = static_cast<uint64_t>(qfmlaInfo.s1Size) * qfmlaInfo.gSize;
        const auto schedule = qfmla_a16c4::CalcSchedule(
            qfmlaInfo.bSize, m, qfmlaInfo.s2Size, qfmlaInfo.aicNum,
            qfmla_a16c4::IsFiaM12Profile(qfmlaInfo.bSize, qfmlaInfo.s1Size, qfmlaInfo.gSize, qfmlaInfo.s2Size));
        const uint64_t maxSections = static_cast<uint64_t>(qfmlaInfo.bSize) * qfmlaInfo.n2Size;
        const uint64_t minRowWords =
            qfmla_a16c4::MetadataRowWords(maxSections, schedule.aic, schedule.aic * qfmla_a16c4::kCvRatio);
        OP_CHECK_IF(static_cast<uint64_t>(metaShape.GetDim(1)) < minRowWords,
                    OP_LOGE(opName, "A16C4 metadata row is too small for the scheduled grid; expected >= %llu words",
                            static_cast<unsigned long long>(minRowWords)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// ParaExistence — metadata 必须传入
// ============================================================================

ge::graphStatus MetadataChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    OP_CHECK_IF(!qfmlaInfo.metadataFlag,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, METADATA_NAME, "provided",
                                                      "metadata must be provided, it is required for scheduling"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
