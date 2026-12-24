/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_MMAD_PV_ARCH92_HPP
#define GBSA_BLOCK_MMAD_PV_ARCH92_HPP

#include <type_traits>
#include "../../../arch92/gbsa_decode_pipeline_arch92.hpp"
#include "../../../arch92/gbsa_tensor_layout_arch92.hpp"
#include "../../arch/gbsa_cross_core_sync.hpp"
#include "../../arch/gbsa_resource.hpp"
#include "../../gbsa_gemm_coord.hpp"
#include "../tile_common/gbsa_tile_mmad.hpp"
#include "../../../tla/gbsa_tla_tensor.hpp"

namespace GbsaKernelArch92 {

struct Mm2L1TileHelper {
    uint32_t mm2L1TileM;
    uint32_t mm2L1TileN;
    uint32_t mm2L1TileKLeft;
    uint32_t mm2L1TileKRight;
    uint32_t pL1BufNum;
    uint32_t vL1BufNum;

    __aicore__ inline Mm2L1TileHelper() = default;

    __aicore__ inline Mm2L1TileHelper(uint32_t m, uint32_t n, uint32_t kl, uint32_t kr, uint32_t pSlots,
                                      uint32_t vSlots)
        : mm2L1TileM(m),
          mm2L1TileN(n),
          mm2L1TileKLeft(kl),
          mm2L1TileKRight(kr),
          pL1BufNum(pSlots),
          vL1BufNum(vSlots)
    {}
};

template <class L0TileShape, class TileCopy, bool isPaged>
class BlockMmadPV {
    using ArchTag = NpuArch::Arch::Ascend960DT;
    using ElementP = typename TileCopy::ElementA;
    using ElementV = typename TileCopy::ElementB;
    using LayoutL1P = typename TileCopy::LayoutTagL1A;
    using LayoutL1V = typename TileCopy::LayoutTagL1B;
    using LayoutL0P = typename TileCopy::LayoutTagL0A;
    using LayoutL0V = typename TileCopy::LayoutTagL0B;
    using Accumulator = typename TileCopy::ElementAccumulator;

public:
    using ElementA = ElementP;
    using ElementB = ElementV;
    using ElementC = float;
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});
    static constexpr uint32_t L0_STAGES = 2U;

    __aicore__ inline BlockMmadPV(NpuArch::Arch::Resource<ArchTag>& resource, uint32_t l1Start,
                                  const Mm2L1TileHelper& tiling)
        : vL1Rows_(tiling.mm2L1TileKRight),
          pL1Slots_(tiling.pL1BufNum),
          vL1Slots_(tiling.vL1BufNum)
    {
        const uint32_t pSlotBytes = tiling.mm2L1TileM * tiling.mm2L1TileKLeft * sizeof(ElementP);
        const uint32_t vSlotBytes = tiling.mm2L1TileN * tiling.mm2L1TileKRight * sizeof(ElementV);
        for (uint32_t slot = 0; slot < pL1Slots_; ++slot) {
            l1P_[slot] = resource.l1Buf.template GetBufferByByte<ElementP>(l1Start + slot * pSlotBytes);
        }
        const uint32_t vStart = l1Start + pL1Slots_ * pSlotBytes;
        for (uint32_t slot = 0; slot < vL1Slots_; ++slot) {
            l1V_[slot] = resource.l1Buf.template GetBufferByByte<ElementV>(vStart + slot * vSlotBytes);
        }
        for (uint32_t slot = 0; slot < L0_STAGES; ++slot) {
            l0P_[slot] = resource.l0ABuf.template GetBufferByByte<ElementP>(slot * ArchTag::L0A_SIZE / L0_STAGES);
            l0V_[slot] = resource.l0BBuf.template GetBufferByByte<ElementV>(slot * ArchTag::L0B_SIZE / L0_STAGES);
            l0O_[slot] = resource.l0CBuf.template GetBufferByByte<Accumulator>(
                ArchTag::L0C_SIZE / 2U + slot * ArchTag::L0C_SIZE / (2U * L0_STAGES));
        }
    }

    template <bool IsShort, class TensorV, class TensorO>
    __aicore__ inline void operator()(TensorV& gmV, TensorO& ubO, NpuArch::GemmCoord shape, uint32_t tileIndex,
                                      uint64_t l0PPrefix, uint64_t l0VPrefix, NpuArch::Arch::CrossCoreFlag probFlag,
                                      NpuArch::Arch::CrossCoreFlag outFlag, AscendC::GlobalTensor<uint64_t> descriptors,
                                      uint32_t groupWords, uint32_t groupRows, uint32_t issue, bool firstHalf,
                                      bool lastHalf, const GbsaRegularA6::DirectKv& direct)
    {
        const uint32_t vSlot = tileIndex % vL1Slots_;
        const uint32_t pSlot = issue % pL1Slots_;
        const uint32_t vFreeEvent = EVENT_ID3 + vSlot;
        const uint32_t groupsPerSlot = 1U + (vL1Rows_ - 1U) / groupRows;
        const uint32_t vReadyBase = EVENT_ID3 + vSlot * groupsPerSlot;
        const uint32_t groupCount = 1U + (shape.k() - 1U) / groupRows;
        auto l1V = tla::MakeTensor(l1V_[vSlot], tla::MakeLayout<ElementV, LayoutL1V>(shape.k(), shape.n()),
                                   NpuArch::Arch::PositionL1{});
        auto l1P = tla::MakeTensor(l1P_[pSlot], tla::MakeLayout<ElementP, LayoutL1P>(shape.m(), shape.k()),
                                   NpuArch::Arch::PositionL1{});

        // A second half reuses L1 V without touching the released descriptor slot.
        if (firstHalf) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(vFreeEvent);
            for (uint32_t group = 0; group < groupCount; ++group) {
                const uint32_t offset = group * groupRows;
                LoadValueGroup<IsShort>(gmV, l1V, descriptors[group * groupWords], offset, shape.n(), direct, tileIndex,
                                        group, min(groupRows, shape.k() - offset));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(vReadyBase + group);
            }
            if (!IsShort || direct.indices == nullptr) {
                // MTE2 already has its source offsets. The descriptor ring can now be reused.
                const uint32_t descriptorFree =
                    GbsaRegularA6::KV_DESCRIPTOR_FREE_FLAG_BASE +
                    GbsaRegularA6::KV_DESCRIPTOR_FLAG_OFFSET[tileIndex % GbsaRegularA6::KV_DESCRIPTOR_SLOTS];
                AscendC::CrossCoreSetFlag<4, PIPE_S>(descriptorFree);
            }
        }
        NpuArch::Arch::CrossCoreWaitFlag<4, PIPE_MTE1>(probFlag);
        if (shape.n() <= L0_TILE_N) {
            Compute<1U, IsShort>(l1P, l1V, ubO, shape, issue, l0PPrefix, l0VPrefix, probFlag, outFlag, vFreeEvent,
                                 vReadyBase, groupRows, firstHalf, lastHalf);
        } else {
            Compute<2U, IsShort>(l1P, l1V, ubO, shape, issue, l0PPrefix, l0VPrefix, probFlag, outFlag, vFreeEvent,
                                 vReadyBase, groupRows, firstHalf, lastHalf);
        }
    }

private:
    static_assert(std::is_same_v<ElementP, ElementV> &&
                  (sizeof(ElementP) == 2U || std::is_same_v<ElementP, fp8_e4m3fn_t>));
    static constexpr uint32_t HEADER_WORDS = 8U;
    static constexpr uint32_t RECORD_WORDS = isPaged ? 4U : 2U;

    template <bool IsShort, class TensorV, class TensorL1V>
    static __aicore__ inline void LoadValueGroup(TensorV& gmV, TensorL1V& l1V,
                                                 AscendC::GlobalTensor<uint64_t> groupInfo, uint32_t rowOffset,
                                                 uint32_t dim, const GbsaRegularA6::DirectKv& direct, uint32_t tile,
                                                 uint32_t group, uint32_t rows)
    {
        constexpr uint32_t elementsPerC0 = NpuArch::BYTE_PER_C0 / sizeof(ElementV);
        const auto& src = gmV.data();
        const auto& storage = l1V.data();
        const AscendC::LocalTensor<ElementV> l1Base(AscendC::TPosition::A1, 0, ArchTag::L1_SIZE / sizeof(ElementV));
        const uint32_t dstAddress = static_cast<uint32_t>(reinterpret_cast<uint64_t>(storage.GetPhyAddr()) -
                                                          reinterpret_cast<uint64_t>(l1Base.GetPhyAddr()));
        const AscendC::LocalTensor<ElementV> dst(AscendC::TPosition::A1, dstAddress, storage.GetSize());
        const uint32_t dstRowStride = tla::get<0, 0>(l1V.stride());
        const uint32_t dstBase = l1V.layout()(l1V.coord());
        AscendC::Nd2NzParams params;
        params.dValue = dim;
        params.srcDValue = tla::get<0>(gmV.stride());
        params.dstNzC0Stride = tla::get<1, 1>(l1V.stride()) / elementsPerC0;
        params.dstNzNStride = dstRowStride / elementsPerC0;
        if (IsShort && direct.indices != nullptr) {
            direct.CopyGroup<false>(src, dst, params, tile, group, rows, dstBase + rowOffset * dstRowStride,
                                    dstRowStride);
            return;
        }
        const __gm__ uint64_t* records = groupInfo.GetPhyAddr();
        const uint32_t blockCount = records[0];
        for (uint32_t record = 0; record < blockCount; ++record) {
            const uint32_t word = HEADER_WORDS + record * RECORD_WORDS;
            const uint64_t sourceOffset = records[word + (isPaged ? 1U : 0U)];
            const uint64_t meta = records[word + (isPaged ? 3U : 1U)];
            const uint32_t length = static_cast<uint32_t>(meta) >> 1U;
            params.ndNum = 1U + static_cast<uint32_t>(meta & 1U);
            params.nValue = length;
            params.srcNdMatrixStride = static_cast<uint32_t>(meta >> 32U);
            params.dstNzMatrixStride = length * dstRowStride;
            AscendC::DataCopy(dst[dstBase + rowOffset * dstRowStride], src[sourceOffset], params);
            rowOffset += params.ndNum * length;
        }
    }

    template <uint32_t D_SLICES, bool IsShort, class TensorL1P, class TensorL1V, class TensorO>
    __aicore__ inline void Compute(TensorL1P& l1P, TensorL1V& l1V, TensorO& ubO, NpuArch::GemmCoord shape,
                                   uint32_t tileIndex, uint64_t l0PPrefix, uint64_t l0VPrefix,
                                   NpuArch::Arch::CrossCoreFlag probFlag, NpuArch::Arch::CrossCoreFlag outFlag,
                                   uint32_t vFreeEvent, uint32_t vReadyBase, uint32_t groupRows, bool firstHalf,
                                   bool lastHalf)
    {
        const uint32_t rows = shape.m();
        const uint32_t dim = shape.n();
        const uint32_t kvRows = shape.k();
        const uint32_t depthSlices = 1U + (kvRows - 1U) / L0_TILE_K;
        const uint32_t dTail = dim - (D_SLICES - 1U) * L0_TILE_N;
        const uint32_t outBaseSlot = tileIndex * D_SLICES;
        const uint32_t depthSlicesPerGroup = groupRows / L0_TILE_K;
        const auto l0OLayout = tla::MakeLayoutL0C(rows, L0_TILE_N);
        for (uint32_t depth = 0; depth < depthSlices; ++depth) {
            const uint32_t k = min(L0_TILE_K, kvRows - depth * L0_TILE_K);
            if (firstHalf && depth % depthSlicesPerGroup == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vReadyBase + depth / depthSlicesPerGroup);
            }
            const uint32_t pSlot = (l0PPrefix + depth) % L0_STAGES;
            const uint32_t pEvent = EVENT_ID0 + pSlot;
            auto l0P = tla::MakeTensor(l0P_[pSlot], tla::MakeLayout<ElementP, LayoutL0P>(rows, k),
                                       NpuArch::Arch::PositionL0A{});

#pragma unroll
            for (uint32_t slice = 0; slice < D_SLICES; ++slice) {
                const uint32_t n = slice + 1U == D_SLICES ? dTail : L0_TILE_N;
                const uint32_t vSlot = (l0VPrefix + depth * D_SLICES + slice) % L0_STAGES;
                const uint32_t vEvent = EVENT_ID2 + vSlot;
                const uint32_t outSlot = (outBaseSlot + slice) % L0_STAGES;
                const uint32_t outEvent = EVENT_ID2 + outSlot;
                auto l0V = tla::MakeTensor(l0V_[vSlot], tla::MakeLayout<ElementV, LayoutL0V>(k, n),
                                           NpuArch::Arch::PositionL0B{});
                auto vTile = GetTile(l1V, tla::MakeCoord(depth * L0_TILE_K, slice * L0_TILE_N), tla::MakeShape(k, n));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(vEvent);
                copyL1V_(l0V, vTile);
                // On the first D slice the subsequent P load orders both operands on MTE1.
                if (!IsShort || slice != 0U) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(vEvent);
                }
                if (lastHalf && depth + 1U == depthSlices && slice + 1U == D_SLICES) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vFreeEvent);
                }

                if (slice == 0U) {
                    auto pTile = GetTile(l1P, tla::MakeCoord(0U, depth * L0_TILE_K), tla::MakeShape(rows, k));
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pEvent);
                    copyL1P_(l0P, pTile);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pEvent);
                    if (depth + 1U == depthSlices) {
                        // The second D slice reads the retained L0A tile.
                        NpuArch::Arch::CrossCoreSetFlag<4, PIPE_MTE1>(probFlag);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pEvent);
                }
                if (!IsShort || slice != 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(vEvent);
                }
                if (depth == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(outEvent);
                }
                auto l0O = tla::MakeTensor(l0O_[outSlot], l0OLayout, NpuArch::Arch::PositionL0C{});
                auto outTile = GetTile(l0O, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, n));
                mm_(outTile, l0P, l0V, rows, n, k, depth == 0U);
                if (slice + 1U == D_SLICES) {
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pEvent);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(vEvent);
            }
        }

        NpuArch::Arch::CrossCoreWaitFlag<4, PIPE_FIX>(outFlag);
        typename TileCopy::template CopyL0CToDst<TensorO> copyOutput;
#pragma unroll
        for (uint32_t slice = 0; slice < D_SLICES; ++slice) {
            const uint32_t n = slice + 1U == D_SLICES ? dTail : L0_TILE_N;
            const uint32_t outSlot = (outBaseSlot + slice) % L0_STAGES;
            const uint32_t outEvent = EVENT_ID2 + outSlot;
            auto l0O = tla::MakeTensor(l0O_[outSlot], l0OLayout, NpuArch::Arch::PositionL0C{});
            auto ubTile =
                GetTile(ubO, tla::MakeCoord(0U, slice * L0_TILE_N),
                        tla::MakeShape(GbsaKernelArch92::AlignUp(rows, 8U), GbsaKernelArch92::AlignUp(n, 8U)));
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(outEvent);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(outEvent);
            copyOutput(ubTile, l0O);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(outEvent);
        }
        NpuArch::Arch::CrossCoreSetFlag<4, PIPE_FIX>(outFlag);
    }

    AscendC::LocalTensor<ElementP> l1P_[3];
    AscendC::LocalTensor<ElementV> l1V_[2];
    AscendC::LocalTensor<ElementP> l0P_[L0_STAGES];
    AscendC::LocalTensor<ElementV> l0V_[L0_STAGES];
    AscendC::LocalTensor<Accumulator> l0O_[L0_STAGES];
    NpuArch::Gemm::Tile::TileMmadTla<ArchTag, ElementP, LayoutL1P> mm_;
    typename TileCopy::CopyL1ToL0A copyL1P_;
    typename TileCopy::CopyL1ToL0B copyL1V_;
    uint32_t vL1Rows_;
    uint32_t pL1Slots_;
    uint32_t vL1Slots_;
};

} // namespace GbsaKernelArch92

#endif // GBSA_BLOCK_MMAD_PV_ARCH92_HPP
