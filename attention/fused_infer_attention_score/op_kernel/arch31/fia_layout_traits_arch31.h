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
 * \file fia_layout_traits_arch31.h
 * \brief arch31 按 layout 收口的 GM offset / stride 计算
 *
 * 把 ProcessLegacy 中散落的 if constexpr layout 分支收敛为编译期 policy，
 * 主循环对 layout 无感；新增 layout 只需新增特化。
 */
#ifndef FIA_LAYOUT_TRAITS_ARCH31_H
#define FIA_LAYOUT_TRAITS_ARCH31_H

#include "fia_public_define_arch31.h"

namespace AttentionCommonArch31 {

// 单 batch 的序列上下文（定长 layout：s1/s2 直接来自 shape）。
struct FiaSeqCtxArch31 {
    uint32_t s1Size = 0;
    uint32_t s2Size = 0;
};

template <FIA_LAYOUT_ARCH31 L>
struct FiaLayoutTraitsArch31 {
    static constexpr bool kIsBnsd = (L == FIA_LAYOUT_ARCH31::BNSD);

    // (b, h, s1Tile) 维度的循环不变量
    static __aicore__ inline void FillRowOffsets(RunInfoArch31& info, const ConstInfoArch31& constInfo, uint32_t bIdx,
                                                 uint32_t hIdx, uint32_t s1Tile, const FiaSeqCtxArch31& seq)
    {
        const uint32_t H = static_cast<uint32_t>(constInfo.qHeadNum);
        const uint32_t D = static_cast<uint32_t>(constInfo.headDim);
        const uint32_t S1 = seq.s1Size;
        info.s2Stride = (seq.s2Size + 15U) & ~15U;
        if constexpr (kIsBnsd) {
            info.qGmOffset = (bIdx * H + hIdx) * S1 * D + s1Tile * D;
            info.mm2ResGmOffset = (bIdx * H + hIdx) * S1 * D + s1Tile * D;
            info.outGmOffset = (bIdx * H + hIdx) * S1 * D + s1Tile * D;
        } else {
            info.qGmOffset = (static_cast<uint64_t>(bIdx) * S1 + s1Tile) * H * D + hIdx * D;
            info.mm2ResGmOffset = (bIdx * H + hIdx) * S1 * D + s1Tile * D;
            info.outGmOffset = (static_cast<uint64_t>(bIdx) * S1 + s1Tile) * H * D + hIdx * D;
        }
    }

    // (s2Tile) 维度的 K/V/P/mask 偏移
    static __aicore__ inline void FillTileOffsets(RunInfoArch31& info, const ConstInfoArch31& constInfo, uint32_t bIdx,
                                                  uint32_t hIdx, uint32_t kvHeadIdx, uint32_t s1Tile, uint32_t s2Tile,
                                                  const FiaSeqCtxArch31& seq)
    {
        const uint32_t H = static_cast<uint32_t>(constInfo.qHeadNum);
        const uint32_t KvH = static_cast<uint32_t>(constInfo.kvHeadNum);
        const uint32_t D = static_cast<uint32_t>(constInfo.headDim);
        const uint32_t S1 = seq.s1Size;
        const uint32_t S2 = seq.s2Size;

        if constexpr (kIsBnsd) {
            info.kGmOffset = ((bIdx * KvH + kvHeadIdx) * S2 + s2Tile) * D;
            info.vGmOffset = info.kGmOffset;
        } else {
            info.kGmOffset = (static_cast<uint64_t>(bIdx) * S2 + s2Tile) * KvH * D + kvHeadIdx * D;
            info.vGmOffset = info.kGmOffset;
        }

        info.pGmOffset = (bIdx * H + hIdx) * S1 * info.s2Stride + s1Tile * info.s2Stride + s2Tile;
        info.mm1ResGmOffset = info.pGmOffset;

        if (constInfo.attenMaskTensorFlag) {
            info.attenMaskGmOffset = static_cast<uint64_t>(bIdx) * constInfo.attenMaskBatchStride +
                                     static_cast<uint64_t>(s1Tile) * S2 + s2Tile;
        }
    }
};

} // namespace AttentionCommonArch31

#endif // FIA_LAYOUT_TRAITS_ARCH31_H
