/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_RESCALE_O_ARCH35_MXFP8_UNION_HPP
#define GBSA_BLOCK_EPILOGUE_RESCALE_O_ARCH35_MXFP8_UNION_HPP

#include "gbsa_block_epilogue_rescale_o_arch35_mxfp8.hpp"

namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionBaseVF {
using namespace AscendC;
using namespace AscendC::Reg;

template <uint16_t D>
__simd_vf__ inline void StaticUnionRescaleActive(__ubuf__ float* accumulator, __ubuf__ float* pv,
                                                 __ubuf__ float* localRowsum, __ubuf__ float* outL, uint32_t validRows,
                                                 uint32_t visibleSlots, uint32_t firstSlot, uint32_t slotCount,
                                                 uint32_t groupSize, __ubuf__ float* runningMax,
                                                 __ubuf__ float* tileMax)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t rows = validRows;
    MaskReg rowMask = UpdateMask<float>(rows);
    RegTensor<float> dm, previous, current;
    RegTensor<float> previous0, previous1, previous2, previous3;
    RegTensor<float> current0, current1, current2, current3;
    RegTensor<float> factors, oldMax, newMax;
    // RescaleO consumes tiles in PV order, independently of Softmax lookahead.
    LoadAlign(oldMax, runningMax);
    LoadAlign(newMax, tileMax);
    FusedExpSub(factors, oldMax, newMax, rowMask);
    StoreAlign(runningMax, newMax, rowMask);
    LoadAlign(previous, outL);
    LoadAlign(current, localRowsum);
    Mul(previous, previous, factors, rowMask);
    Add(current, current, previous, rowMask);
    StoreAlign(outL, current, rowMask);
    uint32_t slots = visibleSlots >> firstSlot;
    const bool allActive = visibleSlots == 0xffffffffU;
    if (allActive) {
        groupSize = validRows;
    }
    for (uint32_t localSlot = 0; localSlot < (allActive ? 1U : slotCount); ++localSlot, slots >>= 1U) {
        if ((slots & 1U) != 0U) {
            const uint32_t start = localSlot * groupSize;
            for (uint32_t row = start; row < start + groupSize; ++row) {
                RegTensor<uint32_t> index;
                Duplicate(index, row);
                Gather(dm, factors, index);
                LoadAlign(previous0, accumulator + row * D + 0);
                if constexpr (D >= 128) {
                    LoadAlign(previous1, accumulator + row * D + 64);
                }
                if constexpr (D >= 192) {
                    LoadAlign(previous2, accumulator + row * D + 128);
                }
                if constexpr (D >= 256) {
                    LoadAlign(previous3, accumulator + row * D + 192);
                }
                LoadAlign(current0, pv + row * D + 0);
                if constexpr (D >= 128) {
                    LoadAlign(current1, pv + row * D + 64);
                }
                if constexpr (D >= 192) {
                    LoadAlign(current2, pv + row * D + 128);
                }
                if constexpr (D >= 256) {
                    LoadAlign(current3, pv + row * D + 192);
                }
                MulAddDst(current0, previous0, dm, all);
                if constexpr (D >= 128) {
                    MulAddDst(current1, previous1, dm, all);
                }
                if constexpr (D >= 192) {
                    MulAddDst(current2, previous2, dm, all);
                }
                if constexpr (D >= 256) {
                    MulAddDst(current3, previous3, dm, all);
                }
                StoreAlign(accumulator + row * D + 0, current0, all);
                if constexpr (D >= 128) {
                    StoreAlign(accumulator + row * D + 64, current1, all);
                }
                if constexpr (D >= 192) {
                    StoreAlign(accumulator + row * D + 128, current2, all);
                }
                if constexpr (D >= 256) {
                    StoreAlign(accumulator + row * D + 192, current3, all);
                }
            }
        }
    }
}

} // namespace NpuArch::Epilogue::Block::GbsaMxfp8UnionBaseVF

namespace NpuArch::Epilogue::Block {

template <typename OutputT, uint32_t QueryCapacity = 32U>
class RescaleOMxfp8Union {
public:
    using ArchTag = Arch::AtlasA5;
    uint32_t D, R;
    using ElementO = OutputT;
    using ElementLse = float;
    struct Buffers {
        uint32_t LOCAL_ROW_SUM_OFFSET;
        uint32_t LSE_OFFSET;
        uint32_t LSE_PACKED_OFFSET;
        uint32_t OUTPUT_SCRATCH_BYTES;
        uint32_t OUTPUT_SCRATCH_OFFSET;
        uint32_t OUT_G_OFFSET;
        uint32_t OUT_L_OFFSET;
        uint32_t O_OFFSET;
        uint32_t PV_OFFSET;
        uint32_t PV_SLOTS;
        uint32_t PV_SLOT_BYTES;
        uint32_t TILE_DM_OFFSET;
        uint32_t TILE_G_OFFSET;
        uint32_t VSCALE_OFFSET;
    };
    Buffers layout;
    using Resource = Arch::Resource<Arch::AtlasA5>;
    __aicore__ inline explicit RescaleOMxfp8Union(Resource& resource, uint32_t dim, uint32_t vecRows,
                                                  const Buffers& buffers, float pScale)
        : D(dim),
          R(vecRows),
          layout(buffers),
          inversePScale_(1.0f / pScale)
    {
        channelScaleUB = resource.ubBuf.template GetBufferByByte<uint16_t>(layout.VSCALE_OFFSET);
        outputUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.O_OFFSET);
        for (uint32_t slot = 0; slot < layout.PV_SLOTS; ++slot) {
            pvUBTensor[slot] =
                resource.ubBuf.template GetBufferByByte<float>(layout.PV_OFFSET + slot * layout.PV_SLOT_BYTES);
        }
        lsePackedUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.LSE_PACKED_OFFSET);
        rowsumUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.LOCAL_ROW_SUM_OFFSET);
        sumUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.OUT_L_OFFSET);
        maxUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.OUT_G_OFFSET);
        lseUBTensor = resource.ubBuf.template GetBufferByByte<float>(layout.LSE_OFFSET);
        resultUBTensor = resource.ubBuf.template GetBufferByByte<OutputT>(layout.OUTPUT_SCRATCH_OFFSET);
        for (uint32_t slot = 0; slot < 4; ++slot) {
            tileMaxUBTensor[slot] = resource.ubBuf.template GetBufferByByte<float>(layout.TILE_G_OFFSET + slot * 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
    }
    __aicore__ inline ~RescaleOMxfp8Union()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
    }
    __aicore__ inline void SetValueScale(const AscendC::GlobalTensor<uint8_t>& scale)
    {
        const auto address = reinterpret_cast<uint64_t>(scale.GetPhyAddr());
        if (address == scaleAddress_) {
            return;
        }
        // Raw KScale uses V_MTE2/MTE2_V 0..5; event 6 is private to RescaleO.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(6);
        AscendC::DataCopy(channelScaleUB.ReinterpretCast<uint8_t>(), scale, D * 2U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
        scaleAddress_ = address;
    }
    __aicore__ inline void BeginTask(uint32_t rows, bool flashDecode)
    {
        (void)flashDecode;
        // The frontend may already own the statistics of the following task.
        GbsaMxfp8BaseVF::InitTaskCallVF<false>(outputUBTensor, sumUBTensor, maxUBTensor, tileMaxUBTensor[0], rows, D);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ConsumeActiveUnionTile(uint32_t statsSlot, uint32_t rows, uint32_t visibleSlots,
                                                  uint32_t firstSlot, uint32_t slotCount, uint32_t groupSize)
    {
        const auto local = rowsumUBTensor[statsSlot * 64U];
        auto* o = reinterpret_cast<__ubuf__ float*>(outputUBTensor.GetPhyAddr());
        auto* pv = reinterpret_cast<__ubuf__ float*>(pvUBTensor[0].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(sumUBTensor.GetPhyAddr());
        auto* localSum = reinterpret_cast<__ubuf__ float*>(local.GetPhyAddr());
        auto* runningMax = reinterpret_cast<__ubuf__ float*>(maxUBTensor.GetPhyAddr());
        auto* tileMax = reinterpret_cast<__ubuf__ float*>(tileMaxUBTensor[statsSlot].GetPhyAddr());
        if (D == 192U) {
            GbsaMxfp8UnionBaseVF::StaticUnionRescaleActive<192U>(o, pv, localSum, sum, rows, visibleSlots, firstSlot,
                                                                 slotCount, groupSize, runningMax, tileMax);
        } else {
            GbsaMxfp8UnionBaseVF::StaticUnionRescaleActive<256U>(o, pv, localSum, sum, rows, visibleSlots, firstSlot,
                                                                 slotCount, groupSize, runningMax, tileMax);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(const AscendC::GlobalTensor<OutputT>& output, const AscendC::GlobalTensor<float>& lse,
                                 uint32_t validRows, bool outputLse, uint32_t headStride, uint32_t lseHeadStride)
    {
        StoreOutput(output, lse, validRows, outputLse, headStride, lseHeadStride, outputUBTensor, sumUBTensor,
                    maxUBTensor);
    }

    __aicore__ inline void StoreUnionToken(const AscendC::GlobalTensor<OutputT>& out,
                                           const AscendC::GlobalTensor<float>& lse, uint32_t first, uint32_t heads,
                                           bool outputLse, uint32_t headStride, uint32_t lseHeadStride)
    {
        StoreOutput(out, lse, heads, outputLse, headStride, lseHeadStride, outputUBTensor[first * D],
                    sumUBTensor[first], maxUBTensor[first]);
    }

    __aicore__ inline void StoreEmpty(const AscendC::GlobalTensor<OutputT>& output,
                                      const AscendC::GlobalTensor<float>& lse, uint32_t validRows, bool outputLse,
                                      uint32_t headStride, uint32_t lseHeadStride)
    {
        if (validRows == 0U) {
            return;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        const uint32_t chunkRows = layout.OUTPUT_SCRATCH_BYTES / (D * static_cast<uint32_t>(sizeof(OutputT)));
        auto lseSource = lseHeadStride == 1U ? lseUBTensor : lsePackedUBTensor;
        GbsaMxfp8BaseVF::FillEmptyOutputCallVF(resultUBTensor, lseSource, min(validRows, chunkRows) * D, validRows,
                                               outputLse, lseHeadStride != 1U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
        for (uint32_t first = 0U; first < validRows; first += chunkRows) {
            const uint32_t rows = min(validRows - first, chunkRows);
            AscendC::DataCopyExtParams copy = {static_cast<uint16_t>(rows), D * static_cast<uint32_t>(sizeof(OutputT)),
                                               0, static_cast<int64_t>((headStride - 1U) * D * sizeof(OutputT)), 0};
            AscendC::DataCopyPad(output[first * headStride * D], resultUBTensor, copy);
        }
        if (outputLse) {
            AscendC::DataCopyExtParams copy = {
                static_cast<uint16_t>(lseHeadStride == 1U ? 1U : validRows),
                static_cast<uint32_t>((lseHeadStride == 1U ? validRows : 1U) * sizeof(float)), 0,
                static_cast<int64_t>((lseHeadStride - 1U) * sizeof(float)), 0};
            AscendC::DataCopyPad(lse, lseSource, copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
    }

private:
    __aicore__ inline void StoreOutput(const AscendC::GlobalTensor<OutputT>& output,
                                       const AscendC::GlobalTensor<float>& lse, uint32_t validRows, bool outputLse,
                                       uint32_t headStride, uint32_t lseHeadStride,
                                       const AscendC::LocalTensor<float>& numerator,
                                       const AscendC::LocalTensor<float>& denominator,
                                       const AscendC::LocalTensor<float>& maximum)
    {
        if (validRows == 0) {
            return;
        }
        // Output conversion shares P storage with the frontend. Preserve its
        // credits while waiting for the current P stores to complete.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        const uint32_t CHUNK_ROWS = layout.OUTPUT_SCRATCH_BYTES / (D * static_cast<uint32_t>(sizeof(OutputT)));
        auto scratch = resultUBTensor;
        for (uint32_t first = 0; first < validRows; first += CHUNK_ROWS) {
            const uint32_t rows = validRows - first < CHUNK_ROWS ? validRows - first : CHUNK_ROWS;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
            GbsaMxfp8FullVF::Normalize<OutputT>(reinterpret_cast<__ubuf__ OutputT*>(scratch.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(numerator.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(denominator.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ uint16_t*>(channelScaleUB.GetPhyAddr()),
                                                first, rows, D, inversePScale_);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::DataCopyExtParams copy = {
                static_cast<uint16_t>(rows), D * static_cast<uint32_t>(sizeof(OutputT)), 0,
                static_cast<int64_t>((headStride - 1) * D * static_cast<uint32_t>(sizeof(OutputT))), 0};
            AscendC::DataCopyPad(output[first * headStride * D], scratch, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        if (outputLse) {
            GbsaMxfp8FullVF::Lse(reinterpret_cast<__ubuf__ float*>(lseUBTensor.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(maximum.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(denominator.GetPhyAddr()), validRows);
            if (lseHeadStride == 1U) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::DataCopyExtParams copy = {1, validRows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(lse, lseUBTensor, copy);
            } else {
                GbsaMxfp8BaseVF::PackLseCallVF(lsePackedUBTensor, lseUBTensor, validRows);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::DataCopyExtParams copy = {static_cast<uint16_t>(validRows), sizeof(float), 0,
                                                   static_cast<int64_t>((lseHeadStride - 1U) * sizeof(float)), 0};
                AscendC::DataCopyPad(lse, lsePackedUBTensor, copy);
            }
        }
        // Only Vector reuses the output and LSE sources. Keep its credits;
        // independent Scalar descriptor work may proceed during the writeback.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
    }

    float inversePScale_;
    uint64_t scaleAddress_ = 0;
    AscendC::LocalTensor<uint16_t> channelScaleUB;
    AscendC::LocalTensor<float> outputUBTensor, pvUBTensor[2], rowsumUBTensor;
    AscendC::LocalTensor<float> lsePackedUBTensor, sumUBTensor, maxUBTensor, lseUBTensor;
    AscendC::LocalTensor<float> tileMaxUBTensor[4];
    AscendC::LocalTensor<OutputT> resultUBTensor;
};

} // namespace NpuArch::Epilogue::Block
#endif
