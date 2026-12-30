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
 * \file recurrent_gated_delta_rule_tiling_cube.cpp
 * \brief Host tiling selection for the arch22 vector+cube mixed decode path.
 */
#include "recurrent_gated_delta_rule_tiling.h"

#include <algorithm>

#include "../op_kernel/recurrent_gated_delta_rule_tiling_key.h"
#include "err/ops_err.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
using namespace RecurrentGatedDeltaRule;

class RecurrentGatedDeltaRuleCubeTiling : public RecurrentGatedDeltaRuleTiling {
public:
    explicit RecurrentGatedDeltaRuleCubeTiling(gert::TilingContext* context)
        : RecurrentGatedDeltaRuleTiling(context)
    {}
    ~RecurrentGatedDeltaRuleCubeTiling() override = default;

protected:
    ge::graphStatus DoOpTiling() override
    {
        ge::graphStatus ret = RecurrentGatedDeltaRuleTiling::DoOpTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        tilingData_.cubePath = 0;
        tilingData_.cubeGroupNum = 0;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoLibApiTiling() override
    {
        ge::graphStatus ret = RecurrentGatedDeltaRuleTiling::DoLibApiTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        // The cube+vector path is enabled on Ascend910B only. On Ascend910_93 the AIV-only path is
        // faster for the target decode shapes (measured on A3), so keep it as the fallback there.
        std::string shortSocVersion;
        if (context_->GetPlatformInfo() == nullptr ||
            !context_->GetPlatformInfo()->GetPlatformRes("version", "Short_SoC_version", shortSocVersion) ||
            shortSocVersion != "Ascend910B") {
            return ge::GRAPH_SUCCESS;
        }
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        const uint64_t aicNum = platform.GetCoreNumAic();
        const bool eligible = (aicNum > 0) && (tilingData_.hasGamaK == 0) && (tilingData_.dk == 128) &&
                              (tilingData_.dv == 128) && (tilingData_.nv > 0) && (tilingData_.nv <= 16) &&
                              (tilingData_.b > 0) && (tilingData_.t > 0);
        if (!eligible) {
            return ge::GRAPH_SUCCESS;
        }
        if (DoCubeMatmulTiling() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_->GetNodeName(), "DoCubeMatmulTiling failed");
            return ge::GRAPH_FAILED;
        }
        const uint64_t totalTasks = static_cast<uint64_t>(tilingData_.b) * tilingData_.nv;
        uint64_t groups = std::min<uint64_t>(aicNum, totalTasks);
        if (groups == 0) {
            groups = 1;
        }
        tilingData_.cubePath = 1;
        tilingData_.cubeGroupNum = static_cast<uint32_t>(groups);
        tilingKey_ = (tilingKey_ == TILING_KEY_RGDR_FP32_STATE) ? TILING_KEY_RGDR_CUBE_FP32_STATE :
                                                                  TILING_KEY_RGDR_CUBE_BF16_STATE;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        ge::graphStatus ret = RecurrentGatedDeltaRuleTiling::GetWorkspaceSize();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        constexpr uint64_t cubeWsPerGroup = 92160;
        if (tilingData_.cubePath == 1) {
            workspaceSize_ += static_cast<uint64_t>(tilingData_.cubeGroupNum) * cubeWsPerGroup;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus PostTiling() override
    {
        ge::graphStatus ret = RecurrentGatedDeltaRuleTiling::PostTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        if (tilingData_.cubePath == 1) {
            context_->SetBlockDim(tilingData_.cubeGroupNum);
        }
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus DoCubeMatmulTiling()
    {
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        uint64_t ubSize = 0;
        uint64_t l1Size = 0;
        uint64_t l0CSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
        constexpr uint32_t baseM = 16;
        constexpr uint32_t baseN = 128;
        constexpr uint32_t baseK = 128;
        matmul_tiling::MultiCoreMatmulTiling mm;
        mm.SetBufferSpace(l1Size, l0CSize, ubSize);
        mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                    false);
        mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                    true);
        mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        mm.SetBias(false);
        mm.SetDim(1);
        mm.SetShape(baseM, baseN, baseK);
        mm.SetOrgShape(baseM, baseN, baseK);
        mm.SetFixSplit(baseM, baseN, baseK);
        if (mm.GetTiling(tilingData_.matmulTilingCube) == -1) {
            OP_LOGE(context_->GetNodeName(), "RGDR cube: GetTiling failed.");
            return ge::GRAPH_FAILED;
        }
        tilingData_.matmulTilingCube.dbL0C = 1;
        tilingData_.matmulTilingCube.stepKa = 1;
        tilingData_.matmulTilingCube.stepKb = 1;
        tilingData_.matmulTilingCube.depthA1 = 1;
        tilingData_.matmulTilingCube.depthB1 = 1;
        tilingData_.matmulTilingCube.stepM = 1;
        tilingData_.matmulTilingCube.stepN = 1;
        return ge::GRAPH_SUCCESS;
    }
};

REGISTER_OPS_TILING_TEMPLATE(RecurrentGatedDeltaRule, RecurrentGatedDeltaRuleCubeTiling, 0xFFFFFFFF);
} // namespace optiling
