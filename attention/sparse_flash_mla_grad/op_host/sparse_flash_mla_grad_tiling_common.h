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
 * \file sparse_flash_mla_grad_tiling_common.h
 * \brief
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <register/tilingdata_base.h>
#include <register/op_impl_registry.h>
#include <tiling/tiling_api.h>
#include "exe_graph/runtime/extended_kernel_context.h"
#include "err/ops_err.h"
#include "log/log.h"

namespace optiling {
namespace smlag {

constexpr const char* BSND_STR = "BSND";
constexpr const char* TND_STR = "TND";
constexpr size_t DIM_0 = 0;
constexpr size_t DIM_1 = 1;
constexpr size_t DIM_2 = 2;
constexpr size_t DIM_3 = 3;
constexpr size_t DIM_4 = 4;

inline void ReportTilingError(const char* opName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName, reason.c_str()}));
}

inline size_t GetOutputInstanceIndex(const gert::ExtendedKernelContext* context, size_t irIndex)
{
    const auto* instance = context->GetIrOutputInstanceInfo(irIndex);
    if (instance == nullptr) {
        // Older graphs use fixed output slots.
        return irIndex;
    }
    return instance->GetInstanceNum() == 0 ? context->GetComputeNodeOutputNum() : instance->GetInstanceStart();
}

inline ge::graphStatus CheckLayouts(const char* opName, const char* layoutQ, const char* layoutKV)
{
    for (const auto& layout : {std::make_pair("layout_q", layoutQ), std::make_pair("layout_kv", layoutKV)}) {
        if (layout.second == nullptr || (strcmp(layout.second, TND_STR) != 0 && strcmp(layout.second, BSND_STR) != 0)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName, layout.first, layout.second == nullptr ? "null" : layout.second, "Expected TND or BSND.");
            return ge::GRAPH_FAILED;
        }
    }
    if (strcmp(layoutQ, layoutKV) != 0) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, "layout_q, layout_kv", std::string(layoutQ) + ", " + layoutKV,
                                                "Both layouts must match.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckAndNormalizeOriWindows(const char* opName, int64_t& oriWinLeft, int64_t& oriWinRight)
{
    if (oriWinLeft < -1 || oriWinRight < -1) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "ori_win_left, ori_win_right",
                                               std::to_string(oriWinLeft) + ", " + std::to_string(oriWinRight),
                                               "Each window size must be -1 or a nonnegative integer.");
        return ge::GRAPH_FAILED;
    }
    // Sequence lengths are int32. Bound the offsets before adding them to token indices.
    oriWinLeft = (oriWinLeft == -1 || oriWinLeft > INT32_MAX) ? INT32_MAX : oriWinLeft;
    oriWinRight = (oriWinRight == -1 || oriWinRight > INT32_MAX) ? INT32_MAX : oriWinRight;
    return ge::GRAPH_SUCCESS;
}

enum class InputLayout : uint32_t {
    BSH = 0,
    SBH = 1,
    BNSD = 2,
    BSND = 3,
    TND
};

enum class InputIndex : uint32_t {
    QUERY = 0,
    ATTENTION_OUT_GRAD,
    ATTENTION_OUT,
    LSE,
    ORI_KV,
    CMP_KV,
    ORI_SPARSE_INDICES,
    CMP_SPARSE_INDICES,
    CU_SEQLENS_Q,
    CU_SEQLENS_ORI_KV,
    CU_SEQLENS_CMP_KV,
    SEQUSED_Q,
    SEQUSED_ORI_KV,
    SEQUSED_CMP_KV,
    CMP_RESIDUAL_KV,
    ORI_TOPK_LENGTH,
    CMP_TOPK_LENGTH,
    SINKS,
    METADATA
};

inline ge::graphStatus CheckAttentionInDtype(gert::TilingContext* context)
{
    const auto* query = context->GetInputDesc(static_cast<size_t>(InputIndex::QUERY));
    const auto* out = context->GetInputDesc(static_cast<size_t>(InputIndex::ATTENTION_OUT));
    OP_CHECK_IF(query == nullptr || out == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), query == nullptr ? "query" : "out"),
                return ge::GRAPH_FAILED);
    if (query->GetDataType() != out->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "out, query",
            std::to_string(out->GetDataType()) + ", " + std::to_string(query->GetDataType()),
            "Both dtypes must match.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

enum class OutputIndex : uint32_t {
    DQ = 0,
    DORI_KV,
    DCMP_KV,
    DSINKS,
    ORI_SOFTMAX_L1_NORM,
    CMP_SOFTMAX_L1_NORM
};

enum class AttrIndex : uint32_t {
    SCALE_VALUE = 0,
    CMP_RATIO,
    ORI_MASK_MODE,
    CMP_MASK_MODE,
    ORI_WIN_LEFT,
    ORI_WIN_RIGHT,
    LAYOUT_Q,
    LAYOUT_KV
};

struct SparseFlashMlaGradCompileInfo {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
    uint64_t l2CacheSize;
    int64_t coreNum;
};

inline int64_t CeilCommon(int64_t num1, int64_t num2)
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

inline uint32_t AlignData(const uint32_t a, const uint32_t b)
{
    if (b == 0U) {
        return a;
    }
    return (a + b - 1U) / b * b;
}

} // namespace smlag
} // namespace optiling
