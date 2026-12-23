/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_BLOCK_EPILOGUE_RESCALE_O_ARCH35_MXFP4_HPP
#define GBSA_BLOCK_EPILOGUE_RESCALE_O_ARCH35_MXFP4_HPP

#include "gbsa_block_epilogue.hpp"
#include "../gbsa_epilogue_dispatch_policy.hpp"
#include "gbsa_block_epilogue_arch35_mxfp4_utils.hpp"
#include "gbsa_l1_merge_vf_arch35.hpp"
#include "mxfp4_vf/vf_rescale_o_fp32_per_channel.h"

#include <type_traits>

namespace NpuArch::Epilogue::Block {

template <typename OutputT>
class RescaleOMxfp4L1;

template <typename OutputT>
class BlockEpilogue<EpilogueAtlasA5Mxfp4RescaleO, OutputT> {
public:
    template <bool UseL1>
    using ForSections = std::conditional_t<UseL1, RescaleOMxfp4L1<OutputT>, BlockEpilogue>;
    using DispatchPolicy = EpilogueAtlasA5Mxfp4RescaleO;
    using ArchTag = typename DispatchPolicy::ArchTag;
    uint32_t D, Q, R;
    using ElementO = OutputT;
    using ElementLse = float;
    using Layout = GbsaKernelArch35::Mxfp4::UBufTileHelper;
    Layout layout;
    using Resource = Arch::Resource<Arch::AtlasA5>;
    __aicore__ inline explicit BlockEpilogue(Resource& resource, const Layout& ubInfo, float log2CxCeil)
        : D(ubInfo.D),
          Q(ubInfo.Q),
          R(ubInfo.R),
          layout(ubInfo),
          log2CxCeil_(log2CxCeil)
    {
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
            dmUBTensor[slot] = resource.ubBuf.template GetBufferByByte<float>(layout.TILE_DM_OFFSET + slot * 256);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
    }
    __aicore__ inline ~BlockEpilogue()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
    }
    __aicore__ inline void BeginTask(uint32_t rows, bool flashDecode)
    {
        if (flashDecode) {
            // A previous partial DMA reads N/G/L until this credit arrives.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        // The frontend may already own the statistics of the following task.
        GbsaMxfp4VF::InitTaskCallVF<false>(outputUBTensor, sumUBTensor, maxUBTensor, tileMaxUBTensor[0], rows, D);
        AscendC::PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void ConsumeTile(uint32_t statsSlot, uint32_t pvSlot, uint32_t rows, bool saveMax)
    {
        GbsaMxfp4VF::RescaleCallVF(outputUBTensor, pvUBTensor[pvSlot], rowsumUBTensor[statsSlot * 64], sumUBTensor,
                                   dmUBTensor[statsSlot], rows, D, R);
        AscendC::PipeBarrier<PIPE_V>();
        // Only final LSE or FD partial output consumes this G snapshot.
        if (saveMax) {
            GbsaMxfp4VF::CopyVectorCallVF(maxUBTensor, tileMaxUBTensor[statsSlot], rows);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline void StorePartial(const AscendC::GlobalTensor<float>& partialO,
                                        const AscendC::GlobalTensor<float>& partialLse, uint32_t validRows)
    {
        if (validRows == 0U) {
            return;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        GbsaMxfp4VF::PreparePartialCallVF(outputUBTensor, lseUBTensor, maxUBTensor, sumUBTensor, validRows, log2CxCeil_,
                                          D);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
        AscendC::DataCopyExtParams copy = {1, validRows * D * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(partialO, outputUBTensor, copy);
        copy.blockLen = validRows * static_cast<uint32_t>(sizeof(float));
        AscendC::DataCopyPad(partialLse, lseUBTensor, copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
    }

    __aicore__ inline void Store(const AscendC::GlobalTensor<OutputT>& output, const AscendC::GlobalTensor<float>& lse,
                                 uint32_t validRows, bool outputLse, uint32_t headStride, uint32_t lseHeadStride)
    {
        StoreOutput(output, lse, validRows, outputLse, headStride, lseHeadStride, outputUBTensor, sumUBTensor,
                    maxUBTensor);
    }

    __aicore__ inline void StoreTile(const AscendC::GlobalTensor<OutputT>& output,
                                     const AscendC::GlobalTensor<float>& lse, uint32_t validRows, bool outputLse,
                                     uint32_t headStride, uint32_t lseHeadStride, uint32_t statsSlot, uint32_t pvSlot)
    {
        // A complete single-tile task has no earlier numerator to rescale.
        StoreOutput(output, lse, validRows, outputLse, headStride, lseHeadStride, pvUBTensor[pvSlot],
                    rowsumUBTensor[statsSlot * 64U], tileMaxUBTensor[statsSlot]);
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
        GbsaMxfp4VF::FillEmptyOutputCallVF(resultUBTensor, lseSource, min(validRows, chunkRows) * D, validRows,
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
        if (outputLse) {
            StoreOutputImpl<true>(output, lse, validRows, headStride, lseHeadStride, numerator, denominator, maximum);
        } else {
            StoreOutputImpl<false>(output, lse, validRows, headStride, lseHeadStride, numerator, denominator, maximum);
        }
    }

    template <bool WriteLse>
    __aicore__ __attribute__((noinline)) inline void StoreOutputImpl(
        const AscendC::GlobalTensor<OutputT>& output, const AscendC::GlobalTensor<float>& lse, uint32_t validRows,
        uint32_t headStride, uint32_t lseHeadStride, const AscendC::LocalTensor<float>& numerator,
        const AscendC::LocalTensor<float>& denominator, const AscendC::LocalTensor<float>& maximum)
    {
        if (validRows == 0) {
            return;
        }
        // Output conversion shares P storage with the frontend. Preserve its
        // credits while waiting for the current P/PScale stores to complete.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        const uint32_t CHUNK_ROWS = layout.OUTPUT_SCRATCH_BYTES / (D * static_cast<uint32_t>(sizeof(OutputT)));
        auto scratch = resultUBTensor;
        for (uint32_t first = 0; first < validRows; first += CHUNK_ROWS) {
            const uint32_t rows = validRows - first < CHUNK_ROWS ? validRows - first : CHUNK_ROWS;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
            GbsaMxfp4VF::NormalizeCallVF<OutputT>(scratch, numerator, denominator, first, rows, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
            AscendC::DataCopyExtParams copy = {
                static_cast<uint16_t>(rows), D * static_cast<uint32_t>(sizeof(OutputT)), 0,
                static_cast<int64_t>((headStride - 1) * D * static_cast<uint32_t>(sizeof(OutputT))), 0};
            AscendC::DataCopyPad(output[first * headStride * D], scratch, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        if constexpr (WriteLse) {
            GbsaMxfp4VF::LseCallVF(lseUBTensor, maximum, denominator, validRows, log2CxCeil_);
            if (lseHeadStride == 1U) {
                // ComputeLse already stores contiguous FP32 values. Keep one
                // transfer for a contiguous GM view, including short row tails.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
                AscendC::DataCopyExtParams copy = {1, validRows * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(lse, lseUBTensor, copy);
            } else {
                GbsaMxfp4VF::PackLseCallVF(lsePackedUBTensor, lseUBTensor, validRows);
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

protected:
    float log2CxCeil_;
    AscendC::LocalTensor<float> outputUBTensor, pvUBTensor[2], rowsumUBTensor;
    AscendC::LocalTensor<float> lsePackedUBTensor, sumUBTensor, maxUBTensor, lseUBTensor;
    AscendC::LocalTensor<float> tileMaxUBTensor[4], dmUBTensor[4];
    AscendC::LocalTensor<OutputT> resultUBTensor;
};

// L1 streaming owns its 2-stage prefetch credits and UB views for the duration of one chunk.
template <typename OutputT>
class RescaleOMxfp4L1 : public BlockEpilogue<EpilogueAtlasA5Mxfp4RescaleO, OutputT> {
    using Base = BlockEpilogue<EpilogueAtlasA5Mxfp4RescaleO, OutputT>;
    using Base::D;
    using Base::log2CxCeil_;
    using Base::lseUBTensor;
    using Base::lsePackedUBTensor;
    using Base::outputUBTensor;
    using Base::sumUBTensor;
    using Base::maxUBTensor;
    using Base::pvUBTensor;
    using Base::rowsumUBTensor;
    using Base::tileMaxUBTensor;

public:
    static constexpr uint32_t PARTIAL_STAGES = Base::Layout::PARTIAL_STAGES;

    __aicore__ inline RescaleOMxfp4L1(typename Base::Resource& resource, const typename Base::Layout& ubInfo,
                                      float log2CxCeil)
        : Base(resource, ubInfo, log2CxCeil)
    {
        for (uint32_t s = 0U; s < PARTIAL_STAGES; ++s) {
            auto& p = partial_[s];
            p.o = resource.ubBuf.template GetBufferByByte<float>(ubInfo.PARTIAL_O_OFFSET +
                                                                 s * ubInfo.PARTIAL_O_SLOT_BYTES);
            p.stats = resource.ubBuf.template GetBufferByByte<float>(ubInfo.PARTIAL_STATS_OFFSET +
                                                                     s * ubInfo.PARTIAL_STATS_SLOT_BYTES);
            p.lse =
                s == 0U ? lseUBTensor : resource.ubBuf.template GetBufferByByte<float>(ubInfo.PARTIAL_LSE_EXTRA_OFFSET);
            p.packedLse = s == 0U ?
                              lsePackedUBTensor :
                              resource.ubBuf.template GetBufferByByte<float>(ubInfo.PARTIAL_LSE_PACKED_EXTRA_OFFSET);
            // The base epilogue owns slot 0's MTE3->V credit (EVENT_ID3).
            if (s != 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(PartialLoadCredit(s));
        }
    }

    __aicore__ inline ~RescaleOMxfp4L1()
    {
        for (uint32_t s = 0U; s < PARTIAL_STAGES; ++s) {
            if (s != 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(PartialLoadCredit(s));
        }
    }

    __aicore__ inline void StorePartial(const AscendC::GlobalTensor<float>& partialO,
                                        const AscendC::GlobalTensor<float>& partialLse, uint32_t rows)
    {
        StoreFirstPartial(partialO, partialLse, rows, AccumulatedChunk());
    }

    __aicore__ inline void StorePartialTile(const AscendC::GlobalTensor<float>& partialO,
                                            const AscendC::GlobalTensor<float>& partialLse, uint32_t rows,
                                            uint32_t statsSlot, uint32_t pvSlot, uint32_t pvFlag)
    {
        StoreFirstPartial(partialO, partialLse, rows, TileChunk(statsSlot, pvSlot, pvFlag));
    }

    // One partial is prefetched at a time; consumer rotates partialSlot_ on completion.
    __aicore__ inline void PrefetchPartial(const AscendC::GlobalTensor<float>& partialO,
                                           const AscendC::GlobalTensor<float>& partialLse, uint32_t rows)
    {
        if (rows == 0U) {
            return;
        }
        const uint32_t s = partialSlot_;
        const auto& p = partial_[s];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(PartialLoadCredit(s));
        AscendC::DataCopyPadExtParams<float> pad(false, 0, 0, 0);
        AscendC::DataCopyPad(p.stats, partialLse, FloatCopy(rows), pad);
        AscendC::DataCopyPad(p.o, partialO, FloatCopy(rows * D), pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(PARTIAL_READY);
    }

    __aicore__ inline void StoreNeutralStats(const AscendC::GlobalTensor<float>& partialLse, uint32_t rows)
    {
        if (rows == 0U) {
            return;
        }
        const uint32_t s = TakePartialSlot();
        const auto& p = partial_[s];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
        GbsaL1MergeVF::FillNeutralStatsCallVF(p.lse, rows);
        PublishToMte3(s);
        AscendC::DataCopyPad(partialLse, p.lse, FloatCopy(rows));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
    }

    __aicore__ inline void MergePrefetchedPartial(const AscendC::GlobalTensor<float>& partialO,
                                                  const AscendC::GlobalTensor<float>& partialLse, uint32_t rows)
    {
        MergeAndWritePartial(partialO, partialLse, rows, AccumulatedChunk());
    }

    __aicore__ inline void MergePrefetchedPartialTile(const AscendC::GlobalTensor<float>& partialO,
                                                      const AscendC::GlobalTensor<float>& partialLse, uint32_t rows,
                                                      uint32_t statsSlot, uint32_t pvSlot, uint32_t pvFlag)
    {
        MergeAndWritePartial(partialO, partialLse, rows, TileChunk(statsSlot, pvSlot, pvFlag));
    }

    __aicore__ inline void MergePrefetchedAndStore(const AscendC::GlobalTensor<OutputT>& output,
                                                   const AscendC::GlobalTensor<float>& lse, uint32_t rows,
                                                   bool writeLse, uint32_t headStride, uint32_t lseHeadStride)
    {
        MergeAndWriteOutput(output, lse, rows, writeLse, headStride, lseHeadStride, AccumulatedChunk());
    }

    __aicore__ inline void MergePrefetchedAndStoreTile(const AscendC::GlobalTensor<OutputT>& output,
                                                       const AscendC::GlobalTensor<float>& lse, uint32_t rows,
                                                       bool writeLse, uint32_t headStride, uint32_t lseHeadStride,
                                                       uint32_t statsSlot, uint32_t pvSlot, uint32_t pvFlag)
    {
        MergeAndWriteOutput(output, lse, rows, writeLse, headStride, lseHeadStride,
                            TileChunk(statsSlot, pvSlot, pvFlag));
    }

    __aicore__ inline void StoreFromPartial(const AscendC::GlobalTensor<OutputT>& output,
                                            const AscendC::GlobalTensor<float>& lse, uint32_t rows, bool writeLse,
                                            uint32_t headStride, uint32_t lseHeadStride)
    {
        if (rows == 0U) {
            return;
        }
        const uint32_t s = TakePartialSlot();
        const auto& p = partial_[s];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(PARTIAL_READY);
        GbsaL1MergeVF::CastFromPartialCallVF<OutputT>(p.o.template ReinterpretCast<OutputT>(), p.o, p.stats, 0U, rows,
                                                      D);
        WriteFinalRows(s, output, lse, p.stats, rows, writeLse, headStride, lseHeadStride);
    }

private:
    struct PartialBuffers {
        AscendC::LocalTensor<float> o, stats, lse, packedLse;
    };
    PartialBuffers partial_[PARTIAL_STAGES];
    uint32_t partialSlot_ = 0U;
    static constexpr uint32_t WEIGHT_OFFSET = 32U;
    static constexpr event_t PARTIAL_READY = EVENT_ID7;
    static constexpr uint32_t NO_PV_FLAG = UINT32_MAX;

    struct Chunk {
        AscendC::LocalTensor<float> numerator, sum, maximum;
        uint32_t pvFlag;
    };

    __aicore__ inline Chunk AccumulatedChunk() const
    {
        return {outputUBTensor, sumUBTensor, maxUBTensor, NO_PV_FLAG};
    }

    __aicore__ inline Chunk TileChunk(uint32_t statsSlot, uint32_t pvSlot, uint32_t pvFlag)
    {
        return {pvUBTensor[pvSlot], rowsumUBTensor[statsSlot * 64U], tileMaxUBTensor[statsSlot], pvFlag};
    }

    __aicore__ inline void ReleasePv(uint32_t flag)
    {
        if (flag != NO_PV_FLAG) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(flag);
        }
    }

    __aicore__ inline event_t PartialStoreEvent(uint32_t s) const
    {
        return static_cast<event_t>(3U + s);
    }
    __aicore__ inline event_t PartialLoadCredit(uint32_t s) const
    {
        return static_cast<event_t>(4U + s);
    }

    __aicore__ inline uint32_t TakePartialSlot()
    {
        const uint32_t slot = partialSlot_;
        partialSlot_ = (slot + 1U) % PARTIAL_STAGES;
        return slot;
    }

    __aicore__ inline AscendC::DataCopyExtParams FloatCopy(uint32_t elements) const
    {
        return {1U, elements * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    }

    __aicore__ inline void PublishToMte3(uint32_t s)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(PartialStoreEvent(s));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(PartialStoreEvent(s));
    }

    __aicore__ inline void StoreFirstPartial(const AscendC::GlobalTensor<float>& partialO,
                                             const AscendC::GlobalTensor<float>& partialLse, uint32_t rows,
                                             const Chunk& cur)
    {
        if (rows == 0U) {
            ReleasePv(cur.pvFlag); // Cube also waits for the empty bank when G == 1.
            return;
        }
        const uint32_t s = TakePartialSlot();
        const auto& p = partial_[s];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
        GbsaMxfp4VF::NormalizeCallVF<float>(p.o, cur.numerator, cur.sum, 0U, rows, D);
        ReleasePv(cur.pvFlag);
        GbsaMxfp4VF::LseCallVF(p.lse, cur.maximum, cur.sum, rows, log2CxCeil_);
        WritePartialRows(s, partialO, partialLse, rows);
    }

    __aicore__ inline void WritePartialRows(uint32_t s, const AscendC::GlobalTensor<float>& partialO,
                                            const AscendC::GlobalTensor<float>& partialLse, uint32_t rows)
    {
        const auto& p = partial_[s];
        PublishToMte3(s);
        AscendC::DataCopyPad(partialO, p.o, FloatCopy(rows * D));
        AscendC::DataCopyPad(partialLse, p.lse, FloatCopy(rows));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
    }

    template <class T>
    __aicore__ inline void MergeIntoSlot(uint32_t s, const Chunk& cur, uint32_t rows)
    {
        const auto& p = partial_[s];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
        GbsaMxfp4VF::LseCallVF(p.lse, cur.maximum, cur.sum, rows, log2CxCeil_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(PARTIAL_READY);
        GbsaL1MergeVF::PrepareMergeWeightsCallVF(p.stats, p.stats[WEIGHT_OFFSET], p.lse, p.stats, p.lse, rows);
        GbsaL1MergeVF::MergeNormalizeCallVF<T>(p.o.template ReinterpretCast<T>(), p.o, cur.numerator, cur.sum, p.stats,
                                               p.stats[WEIGHT_OFFSET], 0U, rows, D);
        ReleasePv(cur.pvFlag);
    }

    __aicore__ inline void MergeAndWritePartial(const AscendC::GlobalTensor<float>& partialO,
                                                const AscendC::GlobalTensor<float>& partialLse, uint32_t rows,
                                                const Chunk& cur)
    {
        if (rows == 0U) {
            ReleasePv(cur.pvFlag);
            return;
        }
        const uint32_t s = TakePartialSlot();
        MergeIntoSlot<float>(s, cur, rows);
        WritePartialRows(s, partialO, partialLse, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(PartialLoadCredit(s));
    }

    __aicore__ inline void MergeAndWriteOutput(const AscendC::GlobalTensor<OutputT>& output,
                                               const AscendC::GlobalTensor<float>& lse, uint32_t rows, bool writeLse,
                                               uint32_t headStride, uint32_t lseHeadStride, const Chunk& cur)
    {
        if (rows == 0U) {
            ReleasePv(cur.pvFlag);
            return;
        }
        const uint32_t s = TakePartialSlot();
        MergeIntoSlot<OutputT>(s, cur, rows);
        WriteFinalRows(s, output, lse, partial_[s].lse, rows, writeLse, headStride, lseHeadStride);
    }

    __aicore__ inline void WriteFinalRows(uint32_t s, const AscendC::GlobalTensor<OutputT>& output,
                                          const AscendC::GlobalTensor<float>& lse,
                                          const AscendC::LocalTensor<float>& localLse, uint32_t rows, bool writeLse,
                                          uint32_t headStride, uint32_t lseHeadStride)
    {
        const auto& p = partial_[s];
        if (writeLse && lseHeadStride != 1U) {
            GbsaMxfp4VF::PackLseCallVF(p.packedLse, localLse, rows);
        }
        PublishToMte3(s);
        AscendC::DataCopyExtParams oCopy = {
            static_cast<uint16_t>(rows), D * static_cast<uint32_t>(sizeof(OutputT)), 0,
            static_cast<int64_t>((headStride - 1U) * D * static_cast<uint32_t>(sizeof(OutputT))), 0};
        AscendC::DataCopyPad(output, p.o.template ReinterpretCast<OutputT>(), oCopy);
        if (writeLse) {
            if (lseHeadStride == 1U) {
                AscendC::DataCopyPad(lse, localLse, FloatCopy(rows));
            } else {
                AscendC::DataCopyExtParams lseCopy = {static_cast<uint16_t>(rows), sizeof(float), 0,
                                                      static_cast<int64_t>((lseHeadStride - 1U) * sizeof(float)), 0};
                AscendC::DataCopyPad(lse, p.packedLse, lseCopy);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(PartialStoreEvent(s));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(PartialLoadCredit(s));
    }
};

} // namespace NpuArch::Epilogue::Block
#endif
