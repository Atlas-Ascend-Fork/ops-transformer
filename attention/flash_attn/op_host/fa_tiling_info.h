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
 * \file fa_tiling_info.h
 * \brief
 */

#ifndef FLASH_ATTN_FA_TILING_INFO_H
#define FLASH_ATTN_FA_TILING_INFO_H

#include <map>
#include <set>
#include <string>
#include <vector>
#include <cstdint>
#include "../../common/op_host/fia_tiling_base.h"
#include "../../common/op_host/fia_tiling_shape.h"
#include "../op_kernel/utils/flash_attn_common_def.h"

namespace optiling {
namespace flash_attn {
// ============================================================
// String name constants for tensor and attribute parameters
// ============================================================
const std::string QUERY_NAME = "q";
const std::string KEY_NAME = "k";
const std::string VALUE_NAME = "v";
const std::string BLOCK_TABLE_NAME = "block_table";
const std::string CU_SEQLENS_Q_NAME = "cu_seqlens_q";
const std::string CU_SEQLENS_KV_NAME = "cu_seqlens_kv";
const std::string SEQUSED_Q_NAME = "seqused_q";
const std::string SEQUSED_KV_NAME = "seqused_kv";
const std::string SINKS_NAME = "sinks";
const std::string METADATA_NAME = "metadata";
const std::string SOFTMAX_SCALE_NAME = "softmax_scale";
const std::string MASK_MODE_NAME = "mask_mode";
const std::string ATTN_MASK_NAME = "attn_mask";
const std::string WIN_LEFT_NAME = "win_left";
const std::string WIN_RIGHT_NAME = "win_right";
const std::string MAX_SEQLEN_Q_NAME = "max_seqlen_q";
const std::string MAX_SEQLEN_KV_NAME = "max_seqlen_kv";
const std::string LAYOUT_Q_NAME = "layout_q";
const std::string LAYOUT_KV_NAME = "layout_kv";
const std::string LAYOUT_OUT_NAME = "layout_out";
const std::string RETURN_SOFTMAX_LSE_NAME = "return_softmax_lse";
const std::string DROPOUT_P_NAME = "dropout_p";
const std::string SEED_NAME = "seed";
const std::string OFFSET_NAME = "offset";
const std::string ATTN_OUT_NAME = "attn_out";
const std::string SOFTMAX_LSE_NAME = "softmax_lse";

// ============================================================
// Input / Attribute / Output Index Constants
// (from flash_attn_tiling_index.h)
// ============================================================

// Inputs Index
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t VALUE_INDEX = 2;
constexpr uint32_t BLOCK_TABLE_INDEX = 3;
constexpr uint32_t CU_SEQLENS_Q_INDEX = 4;
constexpr uint32_t CU_SEQLENS_KV_INDEX = 5;
constexpr uint32_t SEQUSED_Q_INDEX = 6;
constexpr uint32_t SEQUSED_KV_INDEX = 7;
constexpr uint32_t SINKS_INDEX = 8;
constexpr uint32_t ATTN_MASK_INDEX = 9;
constexpr uint32_t METADATA_INDEX = 10;
constexpr uint32_t SEED_INDEX = 11;
constexpr uint32_t OFFSET_INDEX = 12;

// Attributes Index
constexpr uint32_t ATTR_SOFTMAX_SCALE_INDEX = 0; // softmax_mode (scaleValue)
constexpr uint32_t ATTR_MASK_MODE_INDEX = 1;     // mask_mode
constexpr uint32_t ATTR_WIN_LEFT_INDEX = 2;      // win_left (preToken)
constexpr uint32_t ATTR_WIN_RIGHT_INDEX = 3;     // win_right (nextToken)
constexpr uint32_t ATTR_MAX_SEQLEN_Q_INDEX = 4;  // max_seqlen_q
constexpr uint32_t ATTR_MAX_SEQLEN_KV_INDEX = 5; // max_seqlen_kv
constexpr uint32_t ATTR_LAYOUT_Q_INDEX = 6;      // layout_q
constexpr uint32_t ATTR_LAYOUT_KV_INDEX = 7;     // layout_kv
constexpr uint32_t ATTR_LAYOUT_OUT_INDEX = 8;    // layout_out
constexpr uint32_t ATTR_RETURN_LSE_INDEX = 9;    // return_softmax_lse
constexpr uint32_t ATTR_DROPOUT_P_INDEX = 10;    // dropout_p (丢弃概率)

// Legacy aliases for backward compatibility
constexpr uint32_t ATTR_SCALE_INDEX = ATTR_SOFTMAX_SCALE_INDEX;
constexpr uint32_t ATTR_PRE_TOKEN_INDEX = ATTR_WIN_LEFT_INDEX;
constexpr uint32_t ATTR_NEXT_TOKEN_INDEX = ATTR_WIN_RIGHT_INDEX;
constexpr uint32_t SOFTMAX_LSE_FLAG_INDEX = ATTR_RETURN_LSE_INDEX;
constexpr uint32_t ATTR_INPUT_LAYOUT_INDEX = ATTR_LAYOUT_Q_INDEX;
constexpr uint32_t ACTUAL_SEQ_Q_INDEX = CU_SEQLENS_Q_INDEX;
constexpr uint32_t ACTUAL_SEQ_KV_INDEX = CU_SEQLENS_KV_INDEX;

// Output Index
constexpr uint32_t ATTN_OUT_INDEX = 0;
constexpr uint32_t SOFTMAX_LSE_INDEX = 1;

// MaskMode INT_MAX (from flash_attn_tiling_info_parser.h)
constexpr int64_t MASK_MODE_INT_MAX = 2147483647;

// ============================================================
// Enums
// ============================================================

// 复用与 kernel 共用的唯一真源, 保留 MaskMode 名称以兼容现有 host 代码
using MaskMode = FAMaskMode;

using FaLayout = FiaLayout;
using FaTilingShapeCompareParam = FiaTilingShapeCompareParam;
using FaTilingShape = FiaTilingShape;
using FaTilingShapeCompare = FiaTilingShapeCompare;

const std::map<std::string, FaLayout> layoutMap = {{"BSND", FaLayout::BSND},       {"BNSD", FaLayout::BNSD},
                                                   {"TND", FaLayout::TND},         {"PA_BBND", FaLayout::PA_BBND},
                                                   {"PA_BNBD", FaLayout::PA_BNBD}, {"PA_NZ", FaLayout::PA_NZ}};

enum class KvStorageMode : uint32_t {
    BATCH_CONTINUOUS = 0,
    PAGE_ATTENTION = 1
};

enum class FaTilingInOutMode : uint32_t {
    FP16_FP16 = 0,
    BF16_BF16 = 1
};

// ============================================================
// Structs
// ============================================================

struct FARequiredParaInfo {
    const gert::CompileTimeTensorDesc* desc;
    const gert::StorageShape* shape;
};

struct FAOptionalParaInfo {
    const gert::CompileTimeTensorDesc* desc;
    const gert::Tensor* tensor;
};

struct FAParaInfo {
    FARequiredParaInfo query = {nullptr, nullptr};
    FARequiredParaInfo key = {nullptr, nullptr};
    FARequiredParaInfo value = {nullptr, nullptr};

    FAOptionalParaInfo blockTable = {nullptr, nullptr};
    FAOptionalParaInfo cuSeqlensQ = {nullptr, nullptr};
    FAOptionalParaInfo cuSeqlensKv = {nullptr, nullptr};
    FAOptionalParaInfo sequsedQ = {nullptr, nullptr};
    FAOptionalParaInfo sequsedKv = {nullptr, nullptr};
    FAOptionalParaInfo sinks = {nullptr, nullptr};
    FAOptionalParaInfo metadata = {nullptr, nullptr};
    FAOptionalParaInfo attnMask = {nullptr, nullptr};
    FAOptionalParaInfo seed = {nullptr, nullptr};
    FAOptionalParaInfo offset = {nullptr, nullptr};

    const float* softmaxScale = nullptr;
    const int64_t* maskMode = nullptr;
    const int64_t* winLeft = nullptr;
    const int64_t* winRight = nullptr;
    const int64_t* maxSeqlenQ = nullptr;
    const int64_t* maxSeqlenKV = nullptr;
    const char* layoutQ = nullptr;
    const char* layoutKV = nullptr;
    const char* layoutOut = nullptr;
    const int64_t* returnSoftMaxLse = nullptr;
    const float* dropoutP = nullptr;

    FARequiredParaInfo attnOut = {nullptr, nullptr};
    FARequiredParaInfo lseOut = {nullptr, nullptr};
};

// ============================================================
// FaTilingInfo class
// ============================================================

class FaTilingInfo : public TilingInfo {
public:
    const char* opName = nullptr;
    fe::PlatFormInfos* platformInfo = nullptr;
    FAParaInfo opParamInfo;

    // Base Param
    int64_t bSize = 0;
    int64_t n1Size = 0;
    int64_t n2Size = 0;
    int64_t s1Size = 0;
    int64_t s2Size = 0;
    int64_t qkHeadDim = 0;
    int64_t vHeadDim = 0;
    int64_t gSize = 0;
    int64_t qTSize = 0;
    int64_t kTSize = 0;
    float softmaxScale = 0;

    uint64_t totalOutputSize = 0;
    uint64_t totalLseSize = 0;

    // PageAttention
    bool pageAttentionFlag = false;
    int32_t blockSize = 0;
    int64_t blockTypeSize = 0;
    int64_t maxBlockNumPerBatch = 0;
    int64_t totalBlockNum = 0;

    // SeqLengths
    int64_t seqUsedQDims = 0;
    int64_t cuSeqLenQDims = 0;
    int64_t maxSeqQ = 0;
    int64_t maxSeqKv = 0;

    // Mask
    int64_t maskMode = 0;
    uint32_t attenMaskS2Size = 0;
    int64_t winLeft = 0;
    int64_t winRight = 0;

    // Dropout
    float dropoutP = 0.0f;
    bool hasDrop = false;

    // Others Flag
    bool batchHeadConsistency = false;
    bool batchContinuousFlag = true;
    KvStorageMode kvStorageMode = KvStorageMode::BATCH_CONTINUOUS;
    bool softmaxLseFlag = false;
    bool sinksFlag = false;

    // kvcache strides (tensor v2 view inputs). hasViewStride == false means old opbase
    // without view info, key/value are guaranteed contiguous.
    uint64_t keyBnStride = 0;
    uint64_t keyN2Stride = 0;
    uint64_t valueBnStride = 0;
    uint64_t valueN2Stride = 0;
    bool hasViewStride = true;
    // 非连续场景下首个非连续维, -1表示连续, 由parser计算供checker复用
    int32_t keyNonContigDim = -1;
    int32_t valueNonContigDim = -1;

    // DType
    ge::DataType inputQType = ge::DT_FLOAT16;
    ge::DataType inputKvType = ge::DT_FLOAT16;
    ge::DataType outputType = ge::DT_FLOAT16;

    // Layout
    FaLayout qLayout = FaLayout::BSND;
    FaLayout outLayout = FaLayout::BSND;
    FaLayout kvLayout = FaLayout::BSND;
};

// ============================================================
// arch35FA namespace: shape limits, dtype maps, tiling constants
// (from flash_attn_tiling_constants.h)
// ============================================================

namespace arch35FA {
// shape limit
constexpr uint32_t B_LIMIT = 65536;
constexpr uint32_t N1_LIMIT = 256;
constexpr uint32_t N2_LIMIT = 256;
constexpr uint32_t G_LIMIT = 64;
constexpr uint32_t D_LIMIT = 512;
constexpr uint32_t T_LIMIT = 1048576;
constexpr uint32_t H_LIMIT = 65535;
constexpr uint32_t S_LIMIT = 20971520;

constexpr uint32_t INPUT_Q_SHAPE_MIN_DIMS = 3;
constexpr uint32_t INPUT_Q_SHAPE_MAX_DIMS = 4;
constexpr uint32_t INPUT_KV_SHAPE_MIN_DIMS = 3;
constexpr uint32_t INPUT_KV_SHAPE_MAX_DIMS = 5;

constexpr uint32_t DIM_NUM_0 = 0;
constexpr uint32_t DIM_NUM_1 = 1;
constexpr uint32_t DIM_NUM_2 = 2;
constexpr uint32_t DIM_NUM_3 = 3;
constexpr uint32_t DIM_NUM_4 = 4;
constexpr uint32_t DIM_NUM_5 = 5;

// PA
constexpr uint32_t BLOCK_SIZE_MAX_FOR_NO_QUANT = 1024;
constexpr uint32_t BLOCK_SIZE_ALIGN_SIZE_16 = 16;

// sparse mode
constexpr uint32_t SPARSE_OPTIMIZE_ATTENTION_SIZE = 2048;

// mask
constexpr uint32_t MASK_DIM_SS = 2;

// MLA head dims
constexpr uint32_t MLA_QKD_SIZE = 192;
constexpr uint32_t MLA_VD_SIZE = 128;

constexpr uint32_t BYTE_BLOCK = 32;

const std::map<ge::DataType, std::string> DATATYPE_TO_STRING_MAP = {{ge::DT_UNDEFINED, "DT_UNDEFINED"},
                                                                    {ge::DT_FLOAT, "DT_FLOAT"},
                                                                    {ge::DT_FLOAT16, "DT_FLOAT16"},
                                                                    {ge::DT_INT8, "DT_INT8"},
                                                                    {ge::DT_INT16, "DT_INT16"},
                                                                    {ge::DT_UINT16, "DT_UINT16"},
                                                                    {ge::DT_UINT8, "DT_UINT8"},
                                                                    {ge::DT_INT32, "DT_INT32"},
                                                                    {ge::DT_INT64, "DT_INT64"},
                                                                    {ge::DT_UINT32, "DT_UINT32"},
                                                                    {ge::DT_UINT64, "DT_UINT64"},
                                                                    {ge::DT_BOOL, "DT_BOOL"},
                                                                    {ge::DT_DOUBLE, "DT_DOUBLE"},
                                                                    {ge::DT_DUAL, "DT_DUAL"},
                                                                    {ge::DT_DUAL_SUB_INT8, "DT_DUAL_SUB_INT8"},
                                                                    {ge::DT_DUAL_SUB_UINT8, "DT_DUAL_SUB_UINT8"},
                                                                    {ge::DT_COMPLEX32, "DT_COMPLEX32"},
                                                                    {ge::DT_COMPLEX64, "DT_COMPLEX64"},
                                                                    {ge::DT_COMPLEX128, "DT_COMPLEX128"},
                                                                    {ge::DT_QINT8, "DT_QINT8"},
                                                                    {ge::DT_QINT16, "DT_QINT16"},
                                                                    {ge::DT_QINT32, "DT_QINT32"},
                                                                    {ge::DT_QUINT8, "DT_QUINT8"},
                                                                    {ge::DT_QUINT16, "DT_QUINT16"},
                                                                    {ge::DT_RESOURCE, "DT_RESOURCE"},
                                                                    {ge::DT_STRING_REF, "DT_STRING_REF"},
                                                                    {ge::DT_STRING, "DT_STRING"},
                                                                    {ge::DT_VARIANT, "DT_VARIANT"},
                                                                    {ge::DT_BF16, "DT_BFLOAT16"},
                                                                    {ge::DT_INT4, "DT_INT4"},
                                                                    {ge::DT_UINT1, "DT_UINT1"},
                                                                    {ge::DT_INT2, "DT_INT2"},
                                                                    {ge::DT_UINT2, "DT_UINT2"},
                                                                    {ge::DT_HIFLOAT8, "DT_HIFLOAT8"},
                                                                    {ge::DT_FLOAT8_E4M3FN, "DT_FLOAT8_E4M3FN"},
                                                                    {ge::DT_FLOAT4_E2M1, "DT_FLOAT4_E2M1"}};

const std::map<std::string, std::vector<ge::DataType>> DTYPE_SUPPORT_MAP = {
    {QUERY_NAME, {ge::DT_FLOAT16, ge::DT_BF16}}, {KEY_NAME, {ge::DT_FLOAT16, ge::DT_BF16}},
    {VALUE_NAME, {ge::DT_FLOAT16, ge::DT_BF16}}, {ATTN_MASK_NAME, {ge::DT_INT8}},
    {BLOCK_TABLE_NAME, {ge::DT_INT32}},          {ATTN_OUT_NAME, {ge::DT_FLOAT16, ge::DT_BF16}},
    {SOFTMAX_LSE_NAME, {ge::DT_FLOAT}},
};

const std::set<ge::Format> FORMAT_SUPPORT_SET = {ge::FORMAT_ND};
} // namespace arch35FA

} // namespace flash_attn
} // namespace optiling
#endif // FLASH_ATTN_FA_TILING_INFO_H
