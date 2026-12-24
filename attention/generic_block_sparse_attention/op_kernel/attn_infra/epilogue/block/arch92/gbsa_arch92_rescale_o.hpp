/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_ARCH92_RESCALE_O_HPP
#define GBSA_ARCH92_RESCALE_O_HPP

#include <type_traits>
#include "gbsa_arch92_fp8_softmax.hpp"
#include "../../../arch/gbsa_resource.hpp"
#include "../../../arch/gbsa_cross_core_sync.hpp"
#include "../../../gbsa_gemm_coord.hpp"
#include "../../gbsa_epilogue_dispatch_policy.hpp"
#include "../../../../arch92/gbsa_layout_utils_arch92.hpp"
#include "../../../../tla/gbsa_tla_layout.hpp"
#include "../../../../tla/gbsa_tla_tensor.hpp"

namespace NpuArch::Epilogue::Block {

template <LseMode LseMode_, LseFormat LseFormat_, class ElementO, class TileCopy, bool IsFp8 = false>
class GbsaArch92RescaleO {
    static_assert(sizeof(ElementO) == 2U, "The attention output is FP16/BF16");

public:
    using ElementOutput = ElementO;
    struct DispatchPolicy {
        static constexpr LseMode LSE_MODE = LseMode_;
        static constexpr LseFormat LSE_FORMAT = LseFormat_;
    };

    template <class ArchTag>
    __aicore__ inline GbsaArch92RescaleO(Arch::Resource<ArchTag>& resource, const GbsaRegularA6::UbLayout& ub)
        : loStages(ub.loBuffers),
          statsRows(ub.statsRows)
    {
        for (uint32_t i = 0; i < loStages; ++i) {
            loBuffers[i] =
                resource.ubBuf.template GetBufferByByte<float>(ub.lo + i * ub.qRows * ub.dim * sizeof(float));
        }
        go = resource.ubBuf.template GetBufferByByte<float>(ub.go);
        out = resource.ubBuf.template GetBufferByByte<ElementO>(ub.go);
        runningMax = resource.ubBuf.template GetBufferByByte<float>(ub.gm);
        runningSum = resource.ubBuf.template GetBufferByByte<float>(ub.gl);
        dm = resource.ubBuf.template GetBufferByByte<float>(ub.dm);
        lse = resource.ubBuf.template GetBufferByByte<float>(ub.lse);
    }

    template <bool IsShort = false, class TensorO, class TensorLse>
    __aicore__ inline void operator()(TensorO& gmO, TensorLse& gmLse, GemmCoord tile, uint32_t pSlot, uint32_t kvTile,
                                      bool first, bool last, Arch::CrossCoreFlag loFlag, uint32_t tokens,
                                      uint32_t heads, uint64_t tokenStride, uint32_t lseTokenStride, uint32_t stateRow)
    {
        const uint32_t rows = tile.m();
        const uint32_t cols = tile.n();
        const uint32_t stride = RoundUp(cols, 16U);
        AccumulateOutput<IsShort>(tile, pSlot, kvTile, first, last, loFlag, stateRow);

        if (last) {
            if constexpr (LseMode_ == LseMode::OUT_ONLY) {
                auto* maxAddr = reinterpret_cast<__ubuf__ float*>(runningMax.GetPhyAddr());
                auto* sumAddr = reinterpret_cast<__ubuf__ float*>(runningSum.GetPhyAddr());
                auto* lseAddr = reinterpret_cast<__ubuf__ float*>(lse.GetPhyAddr());
                ComputeLse(maxAddr + stateRow, sumAddr + stateRow, lseAddr, rows);
                if (tokens == 1U || lseTokenStride == static_cast<uint64_t>(heads) * tla::get<0>(gmLse.stride())) {
                    StoreLse(gmLse, rows);
                } else {
                    for (uint32_t t = 0; t < tokens; ++t) {
                        auto dst = tla::MakeTensor(gmLse.data()[static_cast<uint64_t>(t) * lseTokenStride],
                                                   gmLse.layout(), Arch::PositionGM{});
                        StoreLse(dst, heads, t * heads);
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            constexpr AscendC::RoundMode round =
                std::is_same_v<ElementO, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;
            const uint32_t outRow = stateRow * (sizeof(float) / sizeof(ElementO));
            AscendC::Cast(out[outRow * stride], go[stateRow * stride], round, rows * stride);
            if (tokens == 1U || tokenStride == static_cast<uint64_t>(heads) * tla::get<0>(gmO.stride())) {
                StoreOutput(gmO, rows, cols, stride, outRow);
            } else {
                for (uint32_t t = 0; t < tokens; ++t) {
                    auto dst = tla::MakeTensor(gmO.data()[t * tokenStride], gmO.layout(), Arch::PositionGM{});
                    StoreOutput(dst, heads, cols, stride, outRow + t * heads);
                }
            }
        }
        if (!IsShort || last) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
    }

    template <bool IsShort = false>
    __aicore__ inline void ProcessPartial(const AscendC::GlobalTensor<float>& partialO,
                                          const AscendC::GlobalTensor<float>& partialLse, GemmCoord tile,
                                          uint32_t pSlot, uint32_t kvTile, bool first, bool last,
                                          Arch::CrossCoreFlag loFlag)
    {
        AccumulateOutput<IsShort>(tile, pSlot, kvTile, first, last, loFlag, 0U);
        if (last) {
            // Short FD tiles hold at most one vector of heads. Partial LSE is contiguous even for BNSD.
            auto* maxAddr = reinterpret_cast<__ubuf__ float*>(runningMax.GetPhyAddr());
            auto* sumAddr = reinterpret_cast<__ubuf__ float*>(runningSum.GetPhyAddr());
            auto* lseAddr = reinterpret_cast<__ubuf__ float*>(lse.GetPhyAddr());
            ComputeLse<IsShort>(maxAddr, sumAddr, lseAddr, tile.m());
            StorePartial<IsShort>(partialO, partialLse, tile);
        }
        if (!IsShort || last) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
    }

    __aicore__ inline void WriteNeutralPartial(const AscendC::GlobalTensor<float>& partialO,
                                               const AscendC::GlobalTensor<float>& partialLse, GemmCoord tile)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::Duplicate(go, 0.0F, tile.m() * RoundUp(tile.n(), 16U));
        AscendC::Duplicate(lse, -3.402823466e+38F, tile.m() * LSE_ROW_STRIDE);
        StorePartial(partialO, partialLse, tile);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

    template <class TensorO, class TensorLse>
    __aicore__ inline void WriteEmptyOutput(TensorO& gmO, TensorLse& gmLse, GemmCoord tile)
    {
        const uint32_t rows = tile.m();
        const uint32_t cols = tile.n();
        const uint32_t stride = RoundUp(cols, 16U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::Duplicate(out, static_cast<ElementO>(0), rows * stride);
        if constexpr (LseMode_ == LseMode::OUT_ONLY) {
            AscendC::Duplicate(lse, -3.402823466e+38F, rows * LSE_ROW_STRIDE);
            StoreLse(gmLse, rows);
        }
        StoreOutput(gmO, rows, cols, stride);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

private:
    static constexpr uint32_t VECTOR_FLOATS = 64U;
    static constexpr uint32_t LSE_ROW_STRIDE = LseFormat_ == LseFormat::BNS1 ? 1U : 8U;

    template <bool IsShort>
    __aicore__ inline void AccumulateOutput(GemmCoord tile, uint32_t pSlot, uint32_t kvTile, bool first, bool last,
                                            Arch::CrossCoreFlag loFlag, uint32_t stateRow)
    {
        const uint32_t rows = tile.m();
        const uint32_t cols = tile.n();
        const uint32_t stride = RoundUp(cols, 16U);
        auto lo = loBuffers[kvTile % loStages];

        Arch::CrossCoreWaitFlag<4, PIPE_V>(loFlag);
        // A short query accumulates into the same GO buffer until its final KV tile.
        // Only the first tile needs to wait for the preceding output or partial store.
        if (!IsShort || first) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
        auto* goAddr = reinterpret_cast<__ubuf__ float*>(go.GetPhyAddr()) + stateRow * stride;
        auto* loAddr = reinterpret_cast<__ubuf__ float*>(lo.GetPhyAddr());
        auto* sumAddr = reinterpret_cast<__ubuf__ float*>(runningSum.GetPhyAddr()) + stateRow;
        auto* dmAddr = reinterpret_cast<__ubuf__ float*>(dm.GetPhyAddr()) + pSlot * statsRows + stateRow;
        if (first && !last) {
            AscendC::DataCopy(go[stateRow * stride], lo, rows * stride);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (first) {
            RescaleRows<false, true>(goAddr, loAddr, dmAddr, sumAddr, rows, cols, stride);
        } else if (last) {
            RescaleRows<true, true>(goAddr, loAddr, dmAddr, sumAddr, rows, cols, stride);
        } else {
            RescaleRows<true, false>(goAddr, loAddr, dmAddr, sumAddr, rows, cols, stride);
        }
        Arch::CrossCoreSetFlag<4, PIPE_V>(loFlag);
    }

    template <bool CompactLse = false>
    __aicore__ inline void StorePartial(const AscendC::GlobalTensor<float>& partialO,
                                        const AscendC::GlobalTensor<float>& partialLse, GemmCoord tile)
    {
        constexpr uint32_t floatsPerBlock = 8U;
        const uint32_t cols = tile.n();
        const uint32_t stride = RoundUp(cols, 16U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        // A short float payload is rounded to a whole block in UB, and written byte-exactly in GM.
        const uint32_t srcGapBlocks = (stride - RoundUp(cols, floatsPerBlock)) / floatsPerBlock;
        const uint32_t dstGapBytes = (stride - cols) * sizeof(float);
        AscendC::DataCopyPad(partialO, go,
                             AscendC::DataCopyExtParams(tile.m(), cols * sizeof(float), srcGapBlocks, dstGapBytes, 0U));
        if constexpr (CompactLse || LseFormat_ == LseFormat::BNS1) {
            AscendC::DataCopyPad(partialLse, lse, AscendC::DataCopyExtParams(1U, tile.m() * sizeof(float), 0U, 0U, 0U));
        } else {
            AscendC::DataCopyPad(partialLse, lse, AscendC::DataCopyExtParams(tile.m(), sizeof(float), 0U, 0U, 0U));
        }
    }

    template <bool Accumulate, bool Normalize>
    static __simd_vf__ inline void RescaleRows(__ubuf__ float* goAddr, __ubuf__ float* loAddr, __ubuf__ float* dmAddr,
                                               __ubuf__ float* sumAddr, uint32_t rows, uint32_t cols, uint32_t stride)
    {
        using namespace AscendC::Reg;
        RegTensor<float> result;
        RegTensor<float> previous;
        RegTensor<float> factor;
        RegTensor<float> sum;
        for (uint32_t row = 0; row < rows; ++row) {
            if constexpr (Accumulate) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, dmAddr + row);
            }
            if constexpr (Normalize) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, sumAddr + row);
            }
            uint32_t remaining = cols;
            for (uint32_t col = 0; col < cols; col += VECTOR_FLOATS) {
                const uint32_t offset = row * stride + col;
                MaskReg mask = UpdateMask<float>(remaining);
                LoadAlign(result, loAddr + offset);
                if constexpr (Accumulate) {
                    LoadAlign(previous, goAddr + offset);
                    Mul(previous, previous, factor, mask);
                    Add(result, previous, result, mask);
                }
                if constexpr (Normalize) {
                    Div(result, result, sum, mask);
                    if constexpr (IsFp8) {
                        Muls(result, result, 1.0f / FP8_P_QUANT_SCALE, mask);
                    }
                }
                StoreAlign<float, StoreDist::DIST_NORM_B32>(goAddr + offset, result, mask);
            }
        }
    }

    template <bool CompactLse = false>
    static __simd_vf__ inline void ComputeLse(__ubuf__ float* maxAddr, __ubuf__ float* sumAddr, __ubuf__ float* lseAddr,
                                              uint32_t rows)
    {
        using namespace AscendC::Reg;
        static constexpr LnSpecificMode lnMode = {MaskMergeMode::ZEROING, AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE};
        RegTensor<float> maximum;
        RegTensor<float> sum;
        RegTensor<float> lseReg;
        if constexpr (CompactLse || LseFormat_ == LseFormat::BNS1) {
            MaskReg mask = UpdateMask<float>(rows);
            LoadAlign(maximum, maxAddr);
            LoadAlign(sum, sumAddr);
            Ln<float, &lnMode>(lseReg, sum, mask);
            Add(lseReg, lseReg, maximum, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(lseAddr, lseReg, mask);
        } else {
            MaskReg mask = CreateMask<float, MaskPattern::VL8>();
            for (uint32_t row = 0; row < rows; ++row) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(maximum, maxAddr + row);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, sumAddr + row);
                Ln<float, &lnMode>(lseReg, sum, mask);
                Add(lseReg, lseReg, maximum, mask);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(lseAddr + row * LSE_ROW_STRIDE, lseReg, mask);
            }
        }
    }

    template <class TensorLse>
    __aicore__ inline void StoreLse(TensorLse& gmLse, uint32_t rows, uint32_t firstRow = 0U)
    {
        AscendC::DataCopyExtParams params;
        if constexpr (LseFormat_ == LseFormat::BNS1) {
            params.blockCount = 1U;
            params.blockLen = rows * sizeof(float);
            params.dstStride = 0U;
        } else {
            params.blockCount = rows;
            params.blockLen = sizeof(float);
            params.dstStride = (tla::get<0>(gmLse.stride()) - 1U) * sizeof(float);
        }
        params.srcStride = 0U;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopyPad(gmLse.data()[gmLse.layout()(gmLse.coord())], lse[firstRow * LSE_ROW_STRIDE], params);
    }

    template <class TensorO>
    __aicore__ inline void StoreOutput(TensorO& gmO, uint32_t rows, uint32_t cols, uint32_t stride,
                                       uint32_t firstRow = 0U)
    {
        auto gmTile = GetTile(gmO, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
        auto ubLayout = tla::MakeLayout(tla::MakeShape(rows, cols), tla::MakeStride(stride, tla::Int<1>{}));
        auto ubO = tla::MakeTensor(out[firstRow * stride], ubLayout, Arch::PositionUB{});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        copyOutput(gmTile, ubO);
    }

    typename TileCopy::CopyUbToGmO copyOutput;
    uint32_t loStages;
    uint32_t statsRows;
    AscendC::LocalTensor<float> loBuffers[2];
    AscendC::LocalTensor<float> go;
    AscendC::LocalTensor<ElementO> out;
    AscendC::LocalTensor<float> runningMax;
    AscendC::LocalTensor<float> runningSum;
    AscendC::LocalTensor<float> dm;
    AscendC::LocalTensor<float> lse;
};

} // namespace NpuArch::Epilogue::Block

#endif // GBSA_ARCH92_RESCALE_O_HPP
