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
 * \file qfmla_seq_len_checker.cpp
 * \brief Checker for cu_seqlens_q, seqused_q, max_seqlen_q/kv ( SeqLengths参数组)
 */

#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "err/ops_err.h"
#include "../qfmla_tiling_info.h"
#include "../qfmla_tiling_info_parser.h"
#include "qfmla_seq_len_checker.h"

namespace optiling {
namespace quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus SeqLenChecker::CheckSingleParaSequsedQ(const QfmlaTilingInfo& qfmlaInfo) const
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.seqUsedQFlag) {
        return ge::GRAPH_SUCCESS; // 可选参数，存在性由 CheckFeature 负责
    }
    // dtype: int32（metadata AICPU 分核消费, kernel metadata 模式下不读取该张量, 全架构统一 int32）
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
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaCuSeqlensQ(const QfmlaTilingInfo& qfmlaInfo) const
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.cuSeqLenQFlag) {
        return ge::GRAPH_SUCCESS;
    }
    // dtype: int32（arch22 kernel 序列张量统一 int32 视图, 全架构统一 int32）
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
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenQ(const QfmlaTilingInfo& qfmlaInfo) const
{
    const char* opName = qfmlaInfo.opName;
    // max_seqlen_q: -1 (未传入) 或 [0, 16]; arch22 int8全量化(BSH)必须显式传入 [1, 32]（对齐IFA现状: 32 MTP最大QS）。
    // arch22 int8 + TND 时该参数无实际用途, 完全忽略(任意值均不影响结果与性能)。
    // 芯片差异用 npuArch 区分
    const bool isArch22 = qfmlaInfo.npuArch == NpuArch::DAV_2201;
    if (isArch22 && qfmlaInfo.layoutQ == QfmlaLayout::TND) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t maxSeqLenQLimit = isArch22 ? 32 : 16;
    // arch22 全量化 kernel 以 max_seqlen_q 作为 s1 切分粒度, 不允许 -1; 其余场景沿用上游: -1 或 [0, 16]
    OP_CHECK_IF(
        isArch22 ? (qfmlaInfo.maxSeqQ < 1 || qfmlaInfo.maxSeqQ > maxSeqLenQLimit) :
                   (qfmlaInfo.maxSeqQ < -1 || qfmlaInfo.maxSeqQ > maxSeqLenQLimit),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "max_seqlen_q", std::to_string(qfmlaInfo.maxSeqQ).c_str(),
            isArch22 ? "max_seqlen_q must be in range [1, 32] when layout_q is BSH in MLA_INT8_FULLQUANT scenario" :
                       "max_seqlen_q must be -1 (not provided) or in range [0, 16]"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenKv(const QfmlaTilingInfo& qfmlaInfo) const
{
    // max_seqlen_kv: -1 (未传入) 或 >= 0。
    OP_CHECK_IF(qfmlaInfo.maxSeqKv < -1,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "max_seqlen_kv",
                                                      std::to_string(qfmlaInfo.maxSeqKv).c_str(),
                                                      "max_seqlen_kv must be -1 (not provided) or >= 0"),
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

ge::graphStatus SeqLenChecker::CheckCuSeqlensLayoutConsistency(const QfmlaTilingInfo& qfmlaInfo) const
{
    const char* opName = qfmlaInfo.opName;
    // layout_q=TND 时, cu_seqlens_q 必须传入; 非 TND 时不支持传入
    if (qfmlaInfo.layoutQ == QfmlaLayout::TND) {
        OP_CHECK_IF(!qfmlaInfo.cuSeqLenQFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, "provided",
                                                          "When layout_q is TND, cu_seqlens_q must be provided"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(qfmlaInfo.cuSeqLenQFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, "not provided",
                                                          "When layout_q is not TND, cu_seqlens_q is not supported"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — 非 TND 时 seqused_q 与 max_seqlen_q 的存在性约束
// (非 arch22: 至少传一个; arch22 int8 全量化: max_seqlen_q 必传, seqused_q 不可替代)
// ============================================================================

ge::graphStatus SeqLenChecker::CheckSequsedMaxSeqlenAtLeastOne(const QfmlaTilingInfo& qfmlaInfo) const
{
    const char* opName = qfmlaInfo.opName;
    // (TND 场景 cu_seqlens_q 已提供精确 Q 长度, 不做此要求)
    if (qfmlaInfo.layoutQ != QfmlaLayout::TND) {
        const bool isArch22 = qfmlaInfo.npuArch == NpuArch::DAV_2201;
        if (isArch22) {
            // arch22 全量化 kernel 以 max_seqlen_q 作为 s1 切分粒度, 必须显式传入;
            // seqused_q 只描述各 batch 实际长度, 无法推导切分粒度, 不能替代
            OP_CHECK_IF(qfmlaInfo.maxSeqQ < 1,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName, "max_seqlen_q", "provided",
                            "when layout_q is BSH in MLA_INT8_FULLQUANT scenario, max_seqlen_q must be provided "
                            "in range [1, 32]"),
                        return ge::GRAPH_FAILED);
        } else {
            // layout_q 为 BSND/BNSD 时, seqused_q 与 max_seqlen_q 至少传入其中一个
            OP_CHECK_IF(!qfmlaInfo.seqUsedQFlag && qfmlaInfo.maxSeqQ < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName, "seqused_q", "provided",
                            "When layout_q is BSND/BNSD, seqused_q and max_seqlen_q must be provided at least one "
                            "of them"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — 非 TND 且传入 max_seqlen_q 时, 必须与 query 的 S 维一致
//
// 触发条件: layout_q 非 TND 且 seqused_q 未传入.
//   - seqused_q 未传: metadata 用 max_seqlen_q 作为逐 batch 的 Q 长度
//                     (actualQuerySeqSize[i] = querySeqSize = max_seqlen_q),
//                     而 kernel 在 GetActualLenDims()==0 时回退 GetDimS1() = query shape 的 S.
//                     两者必须一致, 否则:
//                       max_seqlen_q > S : metadata 分配出 kernel 不存在的 M 块 -> gS1Cur 越界,
//                                          gS1Size - gS1Cur*mBaseSize 无符号下溢, actMSize 翻转
//                                          -> 越界访存 / aicore 超时
//                       max_seqlen_q < S : metadata 切少了 -> 部分 S 行永远不被计算, 结果静默缺失
//   - seqused_q 已传: metadata 与 kernel 都按 seqused_q[b] 逐 batch 取值, 天然一致,
//                     max_seqlen_q 仅作为 upper bound(只校验 seqused_q[i] <= max_seqlen_q),
//                     与 shape 的 S 无关, 因此不做相等约束。
// ============================================================================

ge::graphStatus CheckMaxSeqlenQMatchesShape(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // seqused_q 已传入时逐 batch 长度由它决定, metadata/kernel 两侧一致, 无需约束
    if (qfmlaInfo.layoutQ == QfmlaLayout::TND || qfmlaInfo.maxSeqQ < 0 || qfmlaInfo.seqUsedQFlag) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(static_cast<int64_t>(qfmlaInfo.s1Size) != qfmlaInfo.maxSeqQ,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "max_seqlen_q", std::to_string(qfmlaInfo.maxSeqQ).c_str(),
                    "must equal the S dimension of query when seqused_q is not provided, "
                    "because metadata uses max_seqlen_q as the per-batch Q length for M-axis split"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckCuSeqlensLayoutConsistency(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSequsedMaxSeqlenAtLeastOne(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckMaxSeqlenQMatchesShape(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace quant_flash_mla
} // namespace optiling
