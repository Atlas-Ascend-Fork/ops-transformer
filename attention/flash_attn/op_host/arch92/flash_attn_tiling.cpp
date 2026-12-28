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
 * \file flash_attn_tiling.cpp
 * \brief
 */

#include "flash_attn_tiling_arch92.h"
#include "../flash_attn_tiling.h"
#include "fa_adjust_sinner_souter_arch92.h"
#include <map>
#include <vector>
#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "log/log.h"
#include "../flash_attn_tiling_utils.h"
#include "../../op_kernel/arch92/flash_attn_template_tiling_key_arch92.h"
#include "../../../common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace flash_attn {

void FlashAttnTilingImplArch92::SplitPolicy()
{
    int64_t winLeft = faInfo_->winLeft;
    int64_t winRight = faInfo_->winRight;
    if (faInfo_->maskMode == static_cast<int64_t>(MaskMode::NO_MASK) ||
        faInfo_->maskMode == static_cast<int64_t>(MaskMode::CAUSAL)) {
        winLeft = MASK_MODE_INT_MAX;
        winRight = MASK_MODE_INT_MAX;
    }
    fa_tiling_util::GetConfigInfo(static_cast<uint32_t>(faInfo_->qkHeadDim), static_cast<uint32_t>(faInfo_->vHeadDim),
                                  static_cast<int32_t>(faInfo_->maskMode), faInfo_->maxSeqQ, templateId_, sOuterFactor_,
                                  sInnerFactor_, faInfo_->batchHeadConsistency);

    OP_LOGI(faInfo_->opName,
            "vHeadDim=%lld, maskMode=%lld, maxSeqQ=%lld, templateId=%u, sOuterFactor=%u, sInnerFactor=%u",
            static_cast<long long>(faInfo_->vHeadDim), static_cast<long long>(faInfo_->maskMode),
            static_cast<long long>(faInfo_->maxSeqQ), templateId_, sOuterFactor_, sInnerFactor_);

    CalcNumBlocks(platformInfo_.aicNum);
}

void FlashAttnTilingImplArch92::UpdateTilingKeyConfig()
{
    if (tilingKeyInfo_.templateId == FA_Template_ND) {
        if (faInfo_->qkHeadDim == 64) {
            tilingKeyInfo_.config = 1; // (M=64, S2=256, D=64)
        } else if (faInfo_->qkHeadDim == 72 && faInfo_->vHeadDim == 72) {
            tilingKeyInfo_.config = 11; // (M=64, S2=128, D/DV模板宽128, originalDV=72)
        } else if (faInfo_->qkHeadDim == 128) {
            tilingKeyInfo_.config = 2; // (M=128, S2=128, D=128)
        } else if (faInfo_->qkHeadDim == 192 && faInfo_->vHeadDim == 128) {
            // MLA 非吸收场景：模板 D=192、DV=128、originalDV=128（对齐 arch35 config6）
            tilingKeyInfo_.config = 6; // (M=128, S2=128, D=192, DV=128)
        } else if (faInfo_->qkHeadDim == 256) {
            // mask_mode=4(BAND) 使用基线 M=64 档(config=5)，其余走 M=128 新方案(config=4)
            tilingKeyInfo_.config = (faInfo_->maskMode == static_cast<int64_t>(MaskMode::BAND)) ? 5 : 4;
        } else {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                faInfo_->opName, "qkHeadDim(head_dim of Q/K)", std::to_string(faInfo_->qkHeadDim).c_str(),
                "The value of qkHeadDim(head_dim of Q/K) can only be 64/72/128/192/256");
        }
    } else if (tilingKeyInfo_.templateId == FA_Template_DN_Unmerged_Arch92) {
        // arch92 DN unmerged Q-block 新模板：D64/D72/D128（config 7/8/9）。
        if (faInfo_->qkHeadDim == 64 && faInfo_->vHeadDim == 64) {
            tilingKeyInfo_.config = 7;
        } else if (faInfo_->qkHeadDim == 72 && faInfo_->vHeadDim == 72) {
            tilingKeyInfo_.config = 8;
        } else if (faInfo_->qkHeadDim == 128 && faInfo_->vHeadDim == 128) {
            tilingKeyInfo_.config = 9;
        } else {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                faInfo_->opName, "qkHeadDim/vHeadDim(head_dim of Q/K and V)",
                std::to_string(faInfo_->qkHeadDim).c_str() + std::string("/") +
                    std::to_string(faInfo_->vHeadDim).c_str(),
                "The DN unmerged template supports (D,DV)=(64,64)/(72,72)/(128,128)");
        }
    } else if (tilingKeyInfo_.templateId == FA_Template_DN_Unmerged_Arch92_D192) {
        // D192/DV128 专用模板（templateId=4）独立映射到 config=10，避免与 D<=128 配置混用。
        if (faInfo_->qkHeadDim == 192 && faInfo_->vHeadDim == 128) {
            tilingKeyInfo_.config = 10;
        } else {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(faInfo_->opName, "qkHeadDim/vHeadDim(head_dim of Q/K and V)",
                                                   std::to_string(faInfo_->qkHeadDim).c_str() + std::string("/") +
                                                       std::to_string(faInfo_->vHeadDim).c_str(),
                                                   "The arch92 D192 template supports (D,DV)=(192,128)");
        }
    } else { // FA_Template_DN
        if (faInfo_->qkHeadDim == 64) {
            tilingKeyInfo_.config = 1;
        } else if (faInfo_->qkHeadDim == 128) {
            tilingKeyInfo_.config = 3; // (M=128, S2=256, D=128)
        } else {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(faInfo_->opName, "qkHeadDim(head_dim of Q/K)",
                                                   std::to_string(faInfo_->qkHeadDim).c_str(),
                                                   "The value of qkHeadDim(head_dim of Q/K) can only be 64/128");
        }
    }
}

void FlashAttnTilingImplArch92::UpdateTilingKeyInfo()
{
    UpdateTilingKeyLayout();
    UpdateTilingKeyKvLayout();
    tilingKeyInfo_.hasAttenMask = (faInfo_->maskMode == static_cast<int64_t>(MaskMode::NO_MASK)) ? 0 : 1;
    tilingKeyInfo_.templateId = templateId_;

    UpdateTilingKeyConfig();
}

void FlashAttnTilingImplArch92::GenTilingKey()
{
    UpdateTilingKeyInfo();
    tilingKey_ =
        GET_TPL_TILING_KEY(tilingKeyInfo_.inputLayout, tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.hasAttenMask,
                           tilingKeyInfo_.hasDrop, tilingKeyInfo_.templateId, tilingKeyInfo_.config);
    OP_LOGI(faInfo_->opName, "The tilingkey is %llu.", static_cast<unsigned long long>(tilingKey_));
    OP_LOGI(faInfo_->opName,
            "Tiling key: inputLayout=%llu, kvLayoutType=%llu, hasAttenMask=%d, hasDrop=%d, "
            "templateId=%llu, config=%llu.",
            static_cast<unsigned long long>(tilingKeyInfo_.inputLayout),
            static_cast<unsigned long long>(tilingKeyInfo_.kvLayoutType), tilingKeyInfo_.hasAttenMask,
            tilingKeyInfo_.hasDrop, static_cast<unsigned long long>(tilingKeyInfo_.templateId),
            static_cast<unsigned long long>(tilingKeyInfo_.config));
}

} // namespace flash_attn

using flash_attn::FlashAttnTilingImplArch92;

// 值越小表示优先级越高
REGISTER_TILING_TEMPLATE_FIA(FlashAttn, FlashAttnTilingImplArch92,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_9201),
                                                   static_cast<int32_t>(NpuArch::DAV_9202)}),
                             1);
} // namespace optiling
