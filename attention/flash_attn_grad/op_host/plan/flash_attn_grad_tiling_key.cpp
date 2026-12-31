/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_attn_grad_tiling_key.h"

#include <cmath>

namespace optiling {
namespace {

constexpr uint64_t KEY_SHIFT_LAYOUT = 2;
constexpr uint64_t KEY_SHIFT_MASK_MODE = 3;
constexpr uint64_t KEY_SHIFT_SWIZZLE = 5;
constexpr uint64_t KEY_SHIFT_D_ALIGN = 6;
constexpr uint64_t KEY_SHIFT_DV_ALIGN = 9;
constexpr uint64_t KEY_SHIFT_BN2_MULTIBLK = 12;
constexpr uint64_t KEY_SHIFT_BN2_NEED_ZERO = 13;
constexpr uint64_t KEY_SHIFT_DETER = 14;
constexpr uint64_t KEY_SHIFT_SINK = 15;
constexpr uint64_t KEY_SHIFT_PRE_SFMG = 16;
constexpr uint64_t KEY_SHIFT_DETER_FAMILY = 17;
constexpr uint64_t KEY_SHIFT_NZ_OUT = 22;
constexpr uint64_t KEY_SHIFT_DROP = 23;

uint64_t AlignBits(int64_t align)
{
    if (align == 64) {
        return 0ULL;
    }
    if (align == 128) {
        return 1ULL;
    }
    if (align == 192) {
        return 2ULL;
    }
    if (align == 256) {
        return 3ULL;
    }
    if (align == 512) {
        return 5ULL; // 追加尾部，不动 768 的码点 4（老仓 NUM512 档移植）
    }
    return 4ULL; // 768
}

} // namespace

uint64_t EncodeTilingKey(const FagParsedInfo& info, const FagKernelPlan& kernel, const FagSchedulePlan& schedule)
{
    uint64_t maskModeBits = 0ULL;
    if (info.hasAttenMask && info.maskMode == MASK_MODE_CAUSAL) {
        maskModeBits = 1ULL;
    } else if (info.hasAttenMask && info.maskMode == MASK_MODE_WINDOW) {
        maskModeBits = 2ULL;
    }
    const uint64_t deterBit =
        (info.isDeterministic && (kernel.tmpl == TMPL_BN2GS1S2 || kernel.tmpl == TMPL_BN2S2)) ? 1ULL : 0ULL;
    // This candidate specializes the existing metadata-backed BN2S2 family.
    // Existing non-plan/GS variants retain their original key and behavior.
    const bool preSfmg = info.useDeterPlan && kernel.tmpl == TMPL_BN2S2 &&
                         fag_deter::DecidePreSfmg(info.deterConfig.schedule.route, kernel.dvAlign, info.hasSinks,
                                                  info.s2, schedule.s1Outer);
    // With a zero physical and maximum axis, ordinary TND has no attention tiles.
    // The metadata producer reports zero occupied cores and falls back from BN2S2 to GS.
    const bool hasDrop = info.keepProb < 1.0F;
    const bool emptyGs = info.isTnd && !info.isDeterministic && !info.hasSinks && !hasDrop &&
                         info.maskMode == MASK_MODE_NO_MASK && kernel.dAlign <= 128 &&
                         (kernel.tmpl == TMPL_BN2GS1S2 || kernel.tmpl == TMPL_BN2S2) &&
                         ((info.t1 == 0 && info.s1 == 0) || (info.t2 == 0 && info.s2 == 0));
    // A single vector tile can clear each core's slice. Keep larger slices
    // and signed/nonfinite scales on the general GS path.
    uint64_t outputKind = 0;
    if (emptyGs && !kernel.nzOut && !preSfmg && info.d == info.dv && std::isfinite(info.scaleValue) &&
        info.scaleValue >= 0.0f && info.n1 > 0 && info.n2 > 0 && info.t1 <= INT32_MAX / info.n1 &&
        info.t2 <= INT32_MAX / info.n2) {
        constexpr int64_t elementsPerTile = 126976;
        const int64_t rows = info.t2 == 0 ? info.t1 * info.n1 : info.t2 * info.n2;
        const int64_t workers = static_cast<int64_t>(schedule.blockDim) * 2;
        if (rows * info.d <= workers * elementsPerTile) {
            outputKind = info.t2 == 0 ? 1ULL : 2ULL;
        }
    }
    // The arch92 kernel keeps its legacy closed-form deterministic decoder and
    // does not consume the compile-time family bits; normalize them to LEGACY
    // so arch92 binaries are not multiplied by arch35 family decoders.
    const uint64_t familyBits = info.isArch92 ? 0ULL : static_cast<uint64_t>(schedule.deter.family);
    return static_cast<uint64_t>(kernel.tmpl) | (static_cast<uint64_t>(info.layout) << KEY_SHIFT_LAYOUT) |
           (maskModeBits << KEY_SHIFT_MASK_MODE) | (static_cast<uint64_t>(schedule.swizzle) << KEY_SHIFT_SWIZZLE) |
           (AlignBits(kernel.dAlign) << KEY_SHIFT_D_ALIGN) | (AlignBits(kernel.dvAlign) << KEY_SHIFT_DV_ALIGN) |
           (static_cast<uint64_t>(kernel.isBn2MultiBlk) << KEY_SHIFT_BN2_MULTIBLK) |
           (static_cast<uint64_t>(kernel.bn2NeedZero) << KEY_SHIFT_BN2_NEED_ZERO) | (deterBit << KEY_SHIFT_DETER) |
           (static_cast<uint64_t>(info.hasSinks ? 1 : 0) << KEY_SHIFT_SINK) |
           (static_cast<uint64_t>(preSfmg) << KEY_SHIFT_PRE_SFMG) | (familyBits << KEY_SHIFT_DETER_FAMILY) |
           (static_cast<uint64_t>(kernel.nzOut) << KEY_SHIFT_NZ_OUT) |
           (static_cast<uint64_t>(hasDrop) << KEY_SHIFT_DROP) | (outputKind << FAG_EMPTY_GS_SHIFT);
}

} // namespace optiling
