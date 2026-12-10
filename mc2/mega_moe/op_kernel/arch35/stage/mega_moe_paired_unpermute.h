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
 * \file mega_moe_paired_unpermute.h
 * \brief 按配对 Cube 核完成共享专家 GMM2 分块的顺序，归约 BF16 回传槽。
 */

#ifndef MEGA_MOE_PAIRED_UNPERMUTE_H
#define MEGA_MOE_PAIRED_UNPERMUTE_H

#include "mega_moe_gmm2_combine_arch35.h"
#include "../mega_moe_vf/mega_moe_vf.h"
#include "../../arch35_92/stage/mega_moe_unpermute.h"

namespace MegaMoeImpl {

template <typename W>
__aicore__ inline void RunPairedTileUnpermute(const Params& p)
{
    constexpr uint32_t cols = PairedUnpermuteLayout::COLS;
    const uint32_t batch = p.tilingData->pairedUnpermuteBatchRows;
    const uint32_t topK = p.tilingData->compute.topK;
    const uint32_t h = p.tilingData->compute.h;
    const uint32_t rows = p.tilingData->compute.bs;
    const uint32_t inner = p.tilingData->compute.hiddenDim / p.tilingData->compute.activationOutputDivisor;
    const uint32_t elements = batch * cols;
    const uint32_t metaElements = PairedUnpermuteLayout::MetadataElements(batch, topK);
    const uint32_t bankBytes = PairedUnpermuteLayout::BankBytes(batch, topK);
    const uint32_t lane = MegaMoeHardwarePolicy::GetSubBlockIdx();
    auto* progress = SharedGmm2TileSync::ProgressAddress<true>(&p);
    auto* shared = p.workspace.layout.shared.gmm2Output.get_ptr<bfloat16_t>(p.workspace.base);
    auto* expanded = p.communication.layout.combineSend.get_ptr<bfloat16_t>(p.communication.base);
    auto* output = reinterpret_cast<__gm__ bfloat16_t*>(p.y2GmAddr);
    auto* ids = reinterpret_cast<__gm__ int32_t*>(p.expertIdxGmAddr);
    auto* weights = reinterpret_cast<__gm__ W*>(p.probsGmAddr);
    constexpr uint32_t tileBytes = cols * sizeof(bfloat16_t);
    const uint32_t outputPitch = h * sizeof(bfloat16_t);
    const uint64_t pitch = p.communication.layout.combineRowStrideBytes;
    GmmKernel::BlockScheduler scheduler({rows, h, inner}, GmmKernel::BlockScheduler::Params{asc::te::make_coord(
                                                              int64_t{L1_TILE_M_256}, int64_t{L1_TILE_N})});
    const uint32_t tileCount = scheduler.GetTileNum();
    uint32_t observed = SharedGmm2TileSync::WaitForTile(progress, 0U, 0U);
    if (observed > tileCount) {
        return;
    }
    const uint32_t first = (observed - 1U) % p.tilingData->compute.aicNum;
    // 配对的两个 AIV 各处理当前块的一半有效 M 行，每行覆盖该块的全部 N 列。
    uint32_t sequence = 0;
    for (uint32_t index = first; index < tileCount; index += p.tilingData->compute.aicNum) {
        observed = SharedGmm2TileSync::WaitForTile(progress, observed, index);
        const auto coord = scheduler.GetBlockCoord(index);
        const uint32_t base = Get<M_VALUE>(coord);
        const uint32_t col = Get<N_VALUE>(coord);
        const uint32_t validCols = h - col < cols ? h - col : cols;
        const uint32_t validBytes = validCols * sizeof(bfloat16_t);
        const uint32_t length = rows - base < L1_TILE_M_256 ? rows - base : L1_TILE_M_256;
        const uint32_t middle = (length + 1U) / 2U;
        const uint32_t end = base + (lane == 0 ? middle : length);
        for (uint32_t row = base + (lane == 0 ? 0U : middle); row < end; row += batch) {
            const uint32_t valid = end - row < batch ? end - row : batch;
            // 使用两个 UB 缓冲区，使输入搬运、向量归约和输出写回可以流水重叠。
            const uint8_t bank = sequence++ % PairedUnpermuteBufferSync::BANKS;
            const PairedUnpermuteBufferSync sync(bank);
            auto* routedUb = reinterpret_cast<__ubuf__ bfloat16_t*>(bank * bankBytes);
            auto* sharedUb = routedUb + topK * elements;
            auto* resultUb = sharedUb + elements;
            auto* weightsUb = reinterpret_cast<__ubuf__ float*>(resultUb + elements);
            auto* idsUb = reinterpret_cast<__ubuf__ int32_t*>(weightsUb + metaElements);
            auto* inputWeights = reinterpret_cast<__ubuf__ W*>(idsUb + metaElements);
            sync.BeginInputLoad();
            const uint64_t firstSlot = static_cast<uint64_t>(row) * topK;
            CopyGmToUb(routedUb, expanded + firstSlot * (pitch / sizeof(bfloat16_t)) + col,
                       CopyRows{static_cast<uint16_t>(valid * topK), validBytes, pitch, tileBytes});
            const CopyRows tokenSlice{static_cast<uint16_t>(valid), validBytes, outputPitch, tileBytes};
            CopyGmToUb(sharedUb, shared + static_cast<uint64_t>(row) * h + col, tokenSlice);
            CopyGmToUb(idsUb, ids + firstSlot, valid * topK * sizeof(int32_t));
            if constexpr (Std::IsSame<W, float>::value) {
                CopyGmToUb(weightsUb, weights + firstSlot, valid * topK * sizeof(float));
            } else {
                CopyGmToUb(inputWeights, weights + firstSlot, valid * topK * sizeof(W));
            }
            sync.BeginReduction();
            if constexpr (!Std::IsSame<W, float>::value) {
                CastBf16ToFp32VF(weightsUb, reinterpret_cast<__ubuf__ bfloat16_t*>(inputWeights), valid * topK);
            }
            PairedTileReduce(routedUb, sharedUb, resultUb, weightsUb, idsUb, static_cast<uint16_t>(valid),
                             static_cast<uint16_t>(topK), static_cast<uint16_t>(validCols));
            sync.BeginWriteback();
            CopyUbToGm(output + static_cast<uint64_t>(row) * h + col, resultUb, tokenSlice);
            sync.EndWriteback();
        }
    }
    PairedUnpermuteBufferSync::DrainWritebacks();
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_PAIRED_UNPERMUTE_H
