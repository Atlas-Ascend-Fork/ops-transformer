/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_TILED_PRODUCER_H
#define OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_TILED_PRODUCER_H

#include "mega_mhc_resident_producer.h"

namespace MegaMhc::Schedule::ProducerResidentExternalMix {
constexpr uint32_t kResidentTileSquareSumIndex = 1U;
constexpr uint32_t kResidentInverseRmsIndex = 2U;
constexpr uint32_t kResidentDmaBlockBytes = 32U;

/** Publish Post and HIn from the same tile under one output credit.
 * Neither slot may be reused until both MTE3 readers and the Vector consumer finish.
 */
template <typename T>
__aicore__ inline void StoreResidentTile(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                         Kernel::TiledRowBuffers<T>& buffer, const GlobalTensor<T>& rms1Input,
                                         uint64_t row, uint32_t tile)
{
    const uint32_t count = buffer.Count(tile);
    const uint64_t offset = static_cast<uint64_t>(tile) * tiling.dTile;
    const event_t event = (tile & QuantOutput::kOutputSlotMask) == 0U ? EVENT_ID2 : EVENT_ID3;
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopyExtParams headsCopy{static_cast<uint16_t>(Kernel::kHeadCount), static_cast<uint32_t>(count * sizeof(T)),
                                static_cast<uint32_t>((tiling.dTile - count) * sizeof(T) / kResidentDmaBlockBytes),
                                static_cast<uint32_t>((tiling.d - count) * sizeof(T)), 0U};
    DataCopyExtParams inputCopy{1U, static_cast<uint32_t>(count * sizeof(T)), 0U, 0U, 0U};
    DataCopyPad(tensors.x2Out[row * tiling.k + offset], buffer.Heads(tile), headsCopy);
    DataCopyPad(rms1Input[row * tiling.d + offset], buffer.Input(tile), inputCopy);
    buffer.ReleaseOutput(tile);
}

/** Quantize normalized HIn tiles after the complete-D RMS statistic is available. */
template <typename T>
__aicore__ inline void NormalizeQuantizedResidentRow(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                     Kernel::TiledRowBuffers<T>& buffer, uint64_t row,
                                                     __ubuf__ float* inverse)
{
    buffer.template PrefetchNorm<true>(tensors.rms1Input, row * tiling.d, tensors.gamma1, 0U, 0U);
    for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
        buffer.Wait(tile);
        if (tile + 1U < tiling.dTileCount) {
            buffer.template PrefetchNorm<true>(tensors.rms1Input, row * tiling.d, tensors.gamma1, 0U, tile + 1U);
        }
        auto normalized = buffer.Input(tile);
        auto gamma = buffer.Gamma(tile);
        Compute::ApplyRmsNorm<T>(reinterpret_cast<__ubuf__ T*>(normalized.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ Compute::RmsWeightType*>(gamma.GetPhyAddr()),
                                 buffer.Count(tile), inverse, reinterpret_cast<__ubuf__ T*>(normalized.GetPhyAddr()));
        Kernel::WriteFinalOutput(tensors, tiling, row, tile * tiling.dTile, normalized, buffer.Count(tile), true,
                                 tile & QuantOutput::kOutputSlotMask);
        buffer.ReleaseOutput(tile);
    }
}

/** Keep Post -> external-mix HIn in UB even when a complete row cannot fit.
 * First pass computes rounded Post, rounded HIn and its partial square sum together.
 * Only HIn is reread for full-D normalization; projection subsequently reads the required Post GM output.
 * The epilogue remains coefficient-only, exactly as for complete Resident rows.
 */
template <typename T>
__aicore__ inline void RunTiledResidentProducer(Kernel::Tensors<T>& tensors, const MegaMhcTilingData& tiling,
                                                TPipe* pipe)
{
    if ASCEND_IS_AIV {
        Kernel::TiledRowBuffers<T> buffer;
        buffer.Init(pipe, tiling);
        tensors.quantOutput.Init(pipe, tiling.outputMode == Kernel::kOutputModeMxFp8, tiling.dTile, tiling.dTileTail);
        const auto& rms1Input = tiling.outputMode == Kernel::kOutputModeMxFp8 ? tensors.rms1Input : tensors.hInPrime;
        auto stats = reinterpret_cast<__ubuf__ float*>(buffer.stats.GetPhyAddr());
        for (uint64_t row = GetBlockIdx(); row < tiling.totalRows; row += tiling.activeAiv) {
            Kernel::ZeroFp32Values(stats, Kernel::kRmsStatElements);
            Kernel::CopyGlobalToUb(buffer.coefficients, tensors.hPost, row * Kernel::kHeadCount, Kernel::kHeadCount);
            Kernel::CopyGlobalToUb(buffer.coefficients[kProducerCoefficientPlaneOffset], tensors.hRes,
                                   row * Kernel::kHeadMatrixElements, Kernel::kHeadMatrixElements);
            Kernel::CopyGlobalToUb(buffer.coefficients[kResidentMixOffset], tensors.shiftedPrevMix,
                                   row * Kernel::kHeadCount, Kernel::kHeadCount);
            buffer.template PrefetchHeads<true, false>(tensors, row, 0U);
            for (uint32_t tile = 0U; tile < tiling.dTileCount; ++tile) {
                buffer.Wait(tile);
                if (tile + 1U < tiling.dTileCount) {
                    buffer.template PrefetchHeads<true, false>(tensors, row, tile + 1U);
                }
                auto input = buffer.Input(tile);
                auto heads = buffer.Heads(tile);
                Compute::ComputePostFourHeads<T>(reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ float*>(buffer.coefficients.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ float*>(
                                                     buffer.coefficients[kProducerCoefficientPlaneOffset].GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()), 1U, tiling.dTile,
                                                 0U, buffer.Count(tile));
                Compute::ComputeHInTile<T>(
                    reinterpret_cast<__ubuf__ float*>(buffer.coefficients[kResidentMixOffset].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(heads.GetPhyAddr()), tiling.dTile, 0U, buffer.Count(tile),
                    reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr()), stats + kResidentTileSquareSumIndex);
                Compute::AddFp32Scalar(stats, stats + kResidentTileSquareSumIndex);
                StoreResidentTile(tensors, tiling, buffer, rms1Input, row, tile);
            }
            Compute::FinalizeInverseRms(stats, tiling.d, tiling.normEps, stats + kResidentInverseRmsIndex);
            if (tiling.outputMode == Kernel::kOutputModeMxFp8) {
                NormalizeQuantizedResidentRow(tensors, tiling, buffer, row, stats + kResidentInverseRmsIndex);
            } else {
                Kernel::ApplyTiledNormalization(buffer, tiling, rms1Input, tensors.hInPrime, row * tiling.d,
                                                tensors.gamma1, 0U, stats + kResidentInverseRmsIndex);
            }
        }
        buffer.End();
    }
}
} // namespace MegaMhc::Schedule::ProducerResidentExternalMix

#endif // OPS_TRANSFORMER_MHC_MEGA_MHC_RESIDENT_TILED_PRODUCER_H
