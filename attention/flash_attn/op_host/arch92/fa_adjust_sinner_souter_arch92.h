/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTN_FA_ADJUST_SINNER_SOUTER_ARCH92_H_
#define FLASH_ATTN_FA_ADJUST_SINNER_SOUTER_ARCH92_H_

#include <cstdint>
#include <initializer_list>
#include "../../op_kernel/utils/flash_attn_common_def.h"

namespace optiling {
namespace flash_attn {
namespace fa_tiling_util {

// arch92 不合轴 DN 公共路由条件：maxSeqQ 未知或 <128 时 ND 的 GS1 合轴更能打满 M 维；
// BAND(mask=4) 的稀疏 S2 起止会破坏 DN inner 循环假设，只放开 NO_MASK/CAUSAL。
inline bool IsDnUnmergedEligible(FAMaskMode maskMode, int32_t maxSeqQ)
{
    return maxSeqQ != -1 && maxSeqQ >= 128 && (maskMode == FAMaskMode::NO_MASK || maskMode == FAMaskMode::CAUSAL);
}

// D64/D72/D128 使用统一的 DN 不合轴新模板（D/DV 模板宽 128 + originalDV=72）。
inline bool EnableDnUnmergedArch92(uint32_t qkHeadDim, uint32_t vHeadDim, FAMaskMode maskMode, int32_t maxSeqQ)
{
    const bool supportedD = (qkHeadDim == V_HEAD_DIM_64 && vHeadDim == V_HEAD_DIM_64) ||
                            (qkHeadDim == V_HEAD_DIM_72 && vHeadDim == V_HEAD_DIM_72) ||
                            (qkHeadDim == V_HEAD_DIM_128 && vHeadDim == V_HEAD_DIM_128);
    return supportedD && IsDnUnmergedEligible(maskMode, maxSeqQ);
}

// D192-128 由专用模板承载（templateId=4）：D/DV 不等长且 K 轴固定 64x3 块、KV 仅 2 槽。
inline bool EnableDnUnmergedArch92D192(uint32_t qkHeadDim, uint32_t vHeadDim, FAMaskMode maskMode, int32_t maxSeqQ)
{
    return qkHeadDim == 192U && vHeadDim == V_HEAD_DIM_128 && IsDnUnmergedEligible(maskMode, maxSeqQ);
}

inline void SetMBaseSize(uint32_t vHeadDim, FAMaskMode maskMode, uint32_t& mBaseSize)
{
    if (vHeadDim == V_HEAD_DIM_128) {
        mBaseSize = 128;
    } else if (vHeadDim == V_HEAD_DIM_256) {
        mBaseSize = (maskMode == FAMaskMode::BAND) ? 64U : 128U;
    } else {
        mBaseSize = 64;
    }
}

inline void SetKernelTemplateId(uint32_t qkHeadDim, uint32_t vHeadDim, int32_t maxSeqQ, uint32_t mBaseSize,
                                FAMaskMode maskMode, uint32_t& templateId)
{
    if (maxSeqQ == -1) { // 默认走ND模板，GS1合轴
        templateId = FA_Template_ND;
        return;
    }

    if (vHeadDim == V_HEAD_DIM_128) {
        if (qkHeadDim == 192U) {
            // 192/128 暂时统一走 ND 模板（待 DN 方案确定后删除本分支）
            templateId = FA_Template_ND;
            return;
        }
        if (maxSeqQ < mBaseSize) { // maxSeqQ < mBaseSize时，走ND模板，GS1合轴打满mBase，达成cube bound
            templateId = FA_Template_ND;
        } else if (maskMode == FAMaskMode::BAND) { // BAND: DN模板S2切256，band模式ub不足，走ND模板
            templateId = FA_Template_ND;
        } else {
            templateId = FA_Template_DN_Unmerged;
        }
    } else if (vHeadDim == V_HEAD_DIM_64) {
        templateId = FA_Template_ND;
    } else { // D=256
        templateId = FA_Template_ND;
    }
}

inline void SetS2BaseSize(uint32_t templateId, uint32_t vHeadDim, uint32_t& s2BaseSize)
{
    s2BaseSize = 128;
    if (templateId == FA_Template_DN_Unmerged_Arch92) {
        s2BaseSize = (vHeadDim == V_HEAD_DIM_64) ? 384U : 256U;
    } else if (templateId == FA_Template_DN_Unmerged_Arch92_D192) {
        s2BaseSize = 256U;
    } else if (templateId == FA_Template_ND) {
        if (vHeadDim == V_HEAD_DIM_256 || vHeadDim == V_HEAD_DIM_64) {
            s2BaseSize = 256;
        }
    } else {
        if (vHeadDim == V_HEAD_DIM_128) {
            s2BaseSize = 256;
        }
    }
}

/**
 * @brief 根据算子参数决定模板类型及切块大小，纯函数，不依赖任何类。
 *
 * @param qkHeadDim   Q/K 的 head dim
 * @param vHeadDim    V 的 head dim
 * @param maskMode    mask 模式（0/3/4）
 * @param maxSeqQ     Q 的最大序列长度，-1 表示默认值
 * @param templateId  [out] 模板类型（FA_Template_ND / templateId=2/3/4 等）
 * @param mBaseSize   [out] mBase 切块大小
 * @param s2BaseSize  [out] s2 切块大小
 * @param batchHeadConsistency 是否固定使用 ND 合轴模板
 */
inline void GetConfigInfo(uint32_t qkHeadDim, uint32_t vHeadDim, int32_t maskMode, int32_t maxSeqQ,
                          uint32_t& templateId, uint32_t& mBaseSize, uint32_t& s2BaseSize,
                          bool batchHeadConsistency = false)
{
    const FAMaskMode mask = static_cast<FAMaskMode>(maskMode);
    if (batchHeadConsistency) {
        templateId = FA_Template_ND;
        SetMBaseSize(vHeadDim, mask, mBaseSize);
        SetS2BaseSize(templateId, vHeadDim, s2BaseSize);
        return;
    }
    if (EnableDnUnmergedArch92D192(qkHeadDim, vHeadDim, mask, maxSeqQ)) {
        templateId = FA_Template_DN_Unmerged_Arch92_D192;
        mBaseSize = 128U;
        s2BaseSize = 256U;
        return;
    }
    if (EnableDnUnmergedArch92(qkHeadDim, vHeadDim, mask, maxSeqQ)) {
        templateId = FA_Template_DN_Unmerged_Arch92;
        mBaseSize = 128U;
        s2BaseSize = (vHeadDim == V_HEAD_DIM_64) ? 384U : 256U;
        return;
    }
    SetMBaseSize(vHeadDim, mask, mBaseSize);
    SetKernelTemplateId(qkHeadDim, vHeadDim, maxSeqQ, mBaseSize, mask, templateId);
    SetS2BaseSize(templateId, vHeadDim, s2BaseSize);
}

} // namespace fa_tiling_util
} // namespace flash_attn
} // namespace optiling

#endif // FLASH_ATTN_FA_ADJUST_SINNER_SOUTER_ARCH92_H_
