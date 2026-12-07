/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file fused_infer_attention_score_tiling_arch31.cpp
 * \brief arch31 (KirinX90 / Kirin9030) Tiling 入口实现
 */

#include "fused_infer_attention_score_tiling_arch31.h"
#include "fia_tiling_nonquant_arch31.h"
#include "fused_infer_attention_score_tiling_check_arch31.h"
#include "../fused_infer_attention_score_tiling.h"
#include "../fia_tiling_info.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "err/ops_err.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

// TilingKey 注册：key 定义见 op_kernel/arch31/fia_tiling_key_arch31.h 的 FIA_ARCH31_KEY_TABLE。
// REGISTER_TILING_DATA_CLASS 要求字面量 token，无法由 X-macro 直接生成，故此处手写并辅以
// static_assert + tools/check_arch31_tiling_key.py 双保险。
static_assert(FIA_ARCH31_KEY_LEGACY_BNSD == 6000000000000000000ULL, "arch31 key LEGACY_BNSD drift");
static_assert(FIA_ARCH31_KEY_LEGACY_BSH == 6000000000000000001ULL, "arch31 key LEGACY_BSH drift");
static_assert(FIA_ARCH31_KEY_LEGACY_BSND == 6000000000000000002ULL, "arch31 key LEGACY_BSND drift");
static_assert(FIA_ARCH31_KEY_HP_PREFILL == 6000000000000000016ULL, "arch31 key HP_PREFILL drift");
static_assert(FIA_ARCH31_KEY_HP_DECODE == 6000000000000000032ULL, "arch31 key HP_DECODE drift");
static_assert(FIA_ARCH31_KEY_COUNT == 5U, "arch31 tiling key count changed, update registrations");

// legacy: 3 种 layout（是否有 mask 走 tilingData，不占 key）
REGISTER_TILING_DATA_CLASS(FusedInferAttentionScore_6000000000000000000, FusedInferAttentionScoreTilingData)
REGISTER_TILING_DATA_CLASS(FusedInferAttentionScore_6000000000000000001, FusedInferAttentionScoreTilingData)
REGISTER_TILING_DATA_CLASS(FusedInferAttentionScore_6000000000000000002, FusedInferAttentionScoreTilingData)

// HighPerformance: prefill / decode（headDim 等运行期参数不占 key）
REGISTER_TILING_DATA_CLASS(FusedInferAttentionScore_6000000000000000016, FusedInferAttentionScoreTilingData)
REGISTER_TILING_DATA_CLASS(FusedInferAttentionScore_6000000000000000032, FusedInferAttentionScoreTilingData)

// arch31 Tiling 入口
ge::graphStatus TilingFusedInferAttentionScoreArch31(gert::TilingContext* context)
{
    FusedInferAttentionScoreTilingArch31 tilingArch31(context);
    return tilingArch31.DoOpTiling();
}

ge::graphStatus FusedInferAttentionScoreTilingArch31::DoOpTiling()
{
    // 1. 平台信息获取（Host 侧）
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    // 2. arch31 专属 tiling 检查
    OP_CHECK_IF(CheckArch31Inputs(context_) != ge::GRAPH_SUCCESS,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "arch31 tiling check failed"),
                return ge::GRAPH_FAILED);
    // 3. 单核 BLOCK_DIM=1
    context_->SetBlockDim(1);

    // 4. 调用arch31 non-quant tiling 实现
    FiaTilingNonQuantArch31 fiaTiling(context_);
    OP_CHECK_IF(fiaTiling.DoTiling() != ge::GRAPH_SUCCESS,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "FiaTilingNonQuantArch31 failed"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}
} //  namespace optiling
