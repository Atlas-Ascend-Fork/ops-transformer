/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_FD_COMBINE_ARCH92_H
#define GBSA_FD_COMBINE_ARCH92_H

#include <type_traits>
#include "gbsa_fd_utils_arch92.h"
#include "../attn_infra/arch/gbsa_resource.hpp"
#include "../attn_infra/epilogue/gbsa_epilogue_dispatch_policy.hpp"
#include "gbsa_tensor_layout_arch92.hpp"
#include "gbsa_layout_utils_arch92.hpp"

namespace GbsaKernelArch92 {

struct FdTaskRange {
    uint32_t begin;
    uint32_t end;
    uint32_t step;
    uint32_t firstBlock;
    uint32_t lastBlock;
};

template <bool EnableFD>
__aicore__ inline FdTaskRange GetFdTaskRange(__gm__ const GbsaMetadata::Metadata* meta, uint32_t core,
                                             uint32_t coreCount, int64_t maxBlocks)
{
    const uint32_t saTasks = static_cast<uint32_t>(meta->saTotalTaskNum);
    if constexpr (!EnableFD) {
        return {core, saTasks, coreCount, 0U, 0U};
    }
    if (core >= static_cast<uint32_t>(meta->fdActiveCoreNum)) {
        return {saTasks, saTasks, 1U, 0U, 0U};
    }
    const __gm__ GbsaMetadata::DecodeSchedule& schedule = GbsaFd::DecodeEntry(meta, core);
    // A malformed local range must not make one core leave before the combine barrier.
    if (!GbsaFd::ValidDecodeEntry(schedule, meta->saTotalTaskNum, maxBlocks)) {
        return {saTasks, saTasks, 1U, 0U, 0U};
    }
    return {static_cast<uint32_t>(schedule.baseTaskStart), static_cast<uint32_t>(schedule.baseTaskEnd), 1U,
            static_cast<uint32_t>(schedule.firstBlockStart), static_cast<uint32_t>(schedule.lastBlockEnd)};
}

#ifdef __DAV_VEC__

struct FdPartialOutput {
    AscendC::GlobalTensor<float> o;
    AscendC::GlobalTensor<float> lse;
};

struct FdWorkspace {
    AscendC::GlobalTensor<float> o;
    AscendC::GlobalTensor<float> lse;
    uint32_t groupSize;
    uint32_t oRowStride;
    uint32_t lseTaskStride;

    __aicore__ inline FdPartialOutput GetPartial(uint32_t task, uint32_t headOffset) const
    {
        const uint64_t oOffset = (static_cast<uint64_t>(task) * groupSize + headOffset) * oRowStride;
        const uint64_t lseOffset = static_cast<uint64_t>(task) * lseTaskStride + headOffset;
        return {o[oOffset], lse[lseOffset]};
    }
};

// Merge adjacent Q heads from one FD task together. Each producer writes FP32 normalized O and
// LSE, so the final O is weighted by exp(partial LSE - global LSE).
template <class ElementO, bool OUTPUT_LSE, Format qFormat, bool IsShort = false>
class GbsaFdCombineArch92 {
    static constexpr uint32_t BLOCK_FLOATS = 8U;
    static constexpr uint32_t VECTOR_FLOATS = 64U;
    static constexpr uint32_t MAX_DIM = 256U;
    static constexpr uint32_t MAX_ROW_TILE = BLOCK_FLOATS;
    static constexpr uint32_t WEIGHT_ELEMS = GbsaMetadata::ARCH92_MAX_DECODE_CORES * MAX_ROW_TILE;
    static constexpr uint32_t OUTPUT_ELEMS = MAX_ROW_TILE * MAX_DIM;
    static constexpr uint32_t PARTIAL_SLOTS = IsShort ? 2U : 1U;
    static constexpr uint32_t UB_FLOATS = 2U * WEIGHT_ELEMS + (PARTIAL_SLOTS + 1U) * OUTPUT_ELEMS + MAX_ROW_TILE;
    static_assert(UB_FLOATS * sizeof(float) <= GbsaRegularA6::UB_CAPACITY_BYTES);
    static constexpr float EMPTY_LSE = -3.402823466e+38F;

public:
    __aicore__ inline explicit GbsaFdCombineArch92(NpuArch::Arch::Resource<NpuArch::Arch::Ascend960DT>& resource)
    {
        constexpr uint32_t weightOffset = WEIGHT_ELEMS * sizeof(float);
        constexpr uint32_t outputTmpOffset = weightOffset + WEIGHT_ELEMS * sizeof(float);
        constexpr uint32_t outputAccOffset = outputTmpOffset + PARTIAL_SLOTS * OUTPUT_ELEMS * sizeof(float);
        constexpr uint32_t lseOffset = outputAccOffset + OUTPUT_ELEMS * sizeof(float);
        partialLse_ = resource.ubBuf.template GetBufferByByte<float>(0U);
        weights_ = resource.ubBuf.template GetBufferByByte<float>(weightOffset);
        partialO_ = resource.ubBuf.template GetBufferByByte<float>(outputTmpOffset);
        acc_ = resource.ubBuf.template GetBufferByByte<float>(outputAccOffset);
        out_ = resource.ubBuf.template GetBufferByByte<ElementO>(outputTmpOffset);
        lse_ = resource.ubBuf.template GetBufferByByte<float>(lseOffset);
    }

    template <class CuSeqTensor, class SeqUsedTensor>
    __aicore__ inline void operator()(__gm__ const GbsaMetadata::Metadata* meta, const FdWorkspace& workspace,
                                      const GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData* tilingData,
                                      AscendC::GlobalTensor<ElementO>& output, AscendC::GlobalTensor<float>& outputLse,
                                      CuSeqTensor& cuQ, SeqUsedTensor& usedQ, bool hasUsedQ, uint32_t core,
                                      uint32_t coreCount)
    {
        const uint32_t groupSize = workspace.groupSize;
        const uint32_t dim = tilingData->embeddingSize;
        const uint32_t taskCount = static_cast<uint32_t>(meta->combineTaskNum);
        if (taskCount == 0U) {
            return;
        }
        uint32_t rowTile = min(MAX_ROW_TILE, (taskCount * groupSize + coreCount - 1U) / coreCount);
        uint32_t tilesPerTask = (groupSize + rowTile - 1U) / rowTile;
        if constexpr (IsShort) {
            // Rounding each task separately can spill a few tiles into a second wave.
            // Widen only if all tasks can fit in one wave within the existing UB slots.
            if (taskCount * tilesPerTask > coreCount && taskCount <= coreCount && rowTile < MAX_ROW_TILE) {
                const uint32_t coresPerTask = coreCount / taskCount;
                const uint32_t rowsPerCore = (groupSize + coresPerTask - 1U) / coresPerTask;
                if (rowsPerCore <= MAX_ROW_TILE) {
                    rowTile = rowsPerCore;
                    tilesPerTask = (groupSize + rowTile - 1U) / rowTile;
                }
            }
        }
        const uint32_t workCount = taskCount * tilesPerTask;
        for (uint32_t work = core; work < workCount; work += coreCount) {
            const __gm__ GbsaMetadata::CombineSchedule& schedule = meta->combineSchedules[work / tilesPerTask];
            // Only read partials whose producers own this task and passed range validation.
            if (!ValidProducers(meta, schedule,
                                static_cast<int64_t>(tilingData->topK) + (tilingData->residualBlockMode == 1U))) {
                continue;
            }
            const uint32_t head = (work % tilesPerTask) * rowTile;
            const uint32_t rows = min(rowTile, groupSize - head);
            const uint32_t baseTask = static_cast<uint32_t>(schedule.baseTask);
            const uint32_t firstPartial = static_cast<uint32_t>(schedule.partialStart);
            const uint32_t splitCount = static_cast<uint32_t>(schedule.partialCount);

            if constexpr (IsShort) {
                static_assert(qFormat != Format::TND);
                // The validated partial range is independent of the final output address.
                StartPartialLse(workspace, firstPartial, head, splitCount, rows);
            }
            uint32_t batch = 0U;
            uint32_t token = 0U;
            uint32_t kvHead = 0U;
            BatchSeqInfo qSeq;
            if constexpr (qFormat == Format::TND) {
                uint32_t storageToken = 0U;
                if (!GbsaFd::DecodeTaskStorage(baseTask, tilingData->kvHeads, tilingData->batch, cuQ, usedQ, hasUsedQ,
                                               storageToken, token, batch, kvHead)) {
                    continue;
                }
                ReadBatchSeqInfo<qFormat>(cuQ, usedQ, hasUsedQ, batch, qSeq);
            } else if constexpr (IsShort) {
                kvHead = baseTask % tilingData->kvHeads;
                const uint32_t qToken = baseTask / tilingData->kvHeads;
                if (GbsaRegularA6::FullShortBatch(meta->saTotalTaskNum, tilingData->batch, tilingData->qSeqCapacity,
                                                  tilingData->kvHeads)) {
                    GbsaRegularA6::DecodeFullBatch(qToken, tilingData->qSeqCapacity, batch, token, qSeq);
                } else {
                    DecodeBatchedQToken(qToken, tilingData->batch, tilingData->qSeqCapacity, usedQ, batch, token, qSeq);
                }
            }
            // TND can reject a task before DMA. Short queries already overlap lookup with the LSE copy.
            constexpr bool deferBatchLookup = !IsShort && qFormat != Format::TND;
            uint32_t outputHead;
            uint64_t outputOffset;
            if constexpr (!deferBatchLookup) {
                outputHead = kvHead * groupSize + head;
                outputOffset = GetTensorOffset<qFormat>(qSeq, token, outputHead, tilingData->numHeads, dim);
            }
            if constexpr (!IsShort) {
                StartPartialLse(workspace, firstPartial, head, splitCount, rows);
            }
            const uint32_t rowStride = workspace.oRowStride;
            const uint32_t tileElems = rows * rowStride;
            const uint32_t splitsPerCopy = GbsaRegularA6::PartialBatch(dim, rowStride, rows, OUTPUT_ELEMS);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (IsShort) {
                // The first slot is free after SyncAll or the previous work's drain.
                StartPartialO(workspace, firstPartial, head, min(splitsPerCopy, splitCount), rows, dim, 0U);
            }
            auto* weightData = reinterpret_cast<__ubuf__ float*>(weights_.GetPhyAddr());
            PrepareWeights(reinterpret_cast<__ubuf__ float*>(partialLse_.GetPhyAddr()), weightData,
                           reinterpret_cast<__ubuf__ float*>(lse_.GetPhyAddr()), splitCount, rows);

            AscendC::Duplicate(acc_, 0.0F, tileElems);
            if constexpr (IsShort) {
                AscendC::PipeBarrier<PIPE_V>();
            }
            auto* partialData = reinterpret_cast<__ubuf__ float*>(partialO_.GetPhyAddr());
            auto* accumulator = reinterpret_cast<__ubuf__ float*>(acc_.GetPhyAddr());
            uint32_t slot = 0U;
            for (uint32_t split = 0U; split < splitCount; split += splitsPerCopy) {
                const uint32_t count = min(splitsPerCopy, splitCount - split);
                if constexpr (IsShort) {
                    const uint32_t next = split + count;
                    if (next < splitCount) {
                        // Slot one is initially free. Later refills must follow the last VF read of that slot.
                        if (split != 0U) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        }
                        StartPartialO(workspace, firstPartial + next, head, min(splitsPerCopy, splitCount - next), rows,
                                      dim, slot ^ 1U);
                    }
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    StartPartialO(workspace, firstPartial + split, head, count, rows, dim, 0U);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(static_cast<event_t>(EVENT_ID0 + slot));
                // Keep the original split order and FP32 reduction even when one DMA covers several splits.
                auto* batchData = partialData + slot * OUTPUT_ELEMS;
                for (uint32_t index = 0U; index < count; ++index) {
                    Accumulate(accumulator, batchData + index * tileElems, weightData + (split + index) * BLOCK_FLOATS,
                               rows, dim, rowStride);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                if constexpr (IsShort) {
                    slot ^= 1U;
                }
            }

            constexpr auto round =
                std::is_same_v<ElementO, bfloat16_t> ? AscendC::RoundMode::CAST_RINT : AscendC::RoundMode::CAST_NONE;
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out_, acc_, round, tileElems);
            if constexpr (OUTPUT_LSE && qFormat != Format::TND) {
                // BSND and BNSD both publish LSE in BNSD order. Reuse Partial LSE scratch for the padded scatter.
                PackLseRows((__ubuf__ float*)partialLse_.GetPhyAddr(), (__ubuf__ float*)lse_.GetPhyAddr(), rows);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if constexpr (deferBatchLookup) {
                // Scan Q lengths while the vector pipe finishes the combine and output cast.
                const uint32_t qToken = baseTask / tilingData->kvHeads;
                DecodeBatchedQToken(qToken, tilingData->batch, tilingData->qSeqCapacity, usedQ, batch, token, qSeq);
                outputHead = (baseTask % tilingData->kvHeads) * groupSize + head;
                outputOffset = GetTensorOffset<qFormat>(qSeq, token, outputHead, tilingData->numHeads, dim);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            const uint64_t outputHeadStride = GbsaLayoutHelper<qFormat>::HeadStride(qSeq.storageLen, dim);
            CopyRowsToGm(output[outputOffset], out_, rows, dim, outputHeadStride, rowStride);
            if constexpr (OUTPUT_LSE) {
                const uint64_t lseOffset = GetLseOffset<qFormat>(qSeq, token, outputHead, tilingData->numHeads);
                if constexpr (qFormat == Format::TND) {
                    AscendC::DataCopyPad(outputLse[lseOffset], lse_,
                                         AscendC::DataCopyExtParams(1U, rows * sizeof(float), 0U, 0U, 0U));
                } else {
                    CopyRowsToGm(outputLse[lseOffset], partialLse_, rows, 1U, qSeq.storageLen, BLOCK_FLOATS);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ __attribute__((always_inline)) void StartPartialLse(const FdWorkspace& workspace, uint32_t firstPartial,
                                                                   uint32_t head, uint32_t splitCount, uint32_t rows)
    {
        const auto first = workspace.GetPartial(firstPartial, head);
        AscendC::DataCopyPad(partialLse_, first.lse,
                             AscendC::DataCopyExtParams(splitCount, rows * sizeof(float),
                                                        (workspace.lseTaskStride - rows) * sizeof(float), 0U, 0U),
                             AscendC::DataCopyPadExtParams<float>(false, 0U, 0U, 0.0F));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ __attribute__((always_inline)) void StartPartialO(const FdWorkspace& workspace, uint32_t firstPartial,
                                                                 uint32_t head, uint32_t count, uint32_t rows,
                                                                 uint32_t dim, uint32_t slot)
    {
        const auto partial = workspace.GetPartial(firstPartial, head);
        const uint32_t stride = workspace.oRowStride;
        const auto dst = partialO_[slot * OUTPUT_ELEMS];
        if (count > 1U) {
            // PartialBatch allows a strided multi-split copy only when each row is contiguous.
            const uint32_t gap = (workspace.groupSize - rows) * stride;
            AscendC::DataCopyPad(
                dst, partial.o,
                AscendC::DataCopyExtParams(count, rows * stride * sizeof(float), gap * sizeof(float), 0U, 0U),
                AscendC::DataCopyPadExtParams<float>(false, 0U, 0U, 0.0F));
        } else {
            const uint32_t copyStride = (stride - GbsaKernelArch92::AlignUp(dim, BLOCK_FLOATS)) / BLOCK_FLOATS;
            AscendC::DataCopyPad(
                dst, partial.o,
                AscendC::DataCopyExtParams(rows, dim * sizeof(float), (stride - dim) * sizeof(float), copyStride, 0U),
                AscendC::DataCopyPadExtParams<float>(false, 0U, 0U, 0.0F));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(static_cast<event_t>(EVENT_ID0 + slot));
    }

    static __aicore__ inline bool ValidProducers(const __gm__ GbsaMetadata::Metadata* meta,
                                                 const __gm__ GbsaMetadata::CombineSchedule& merge, int64_t maxBlocks)
    {
        for (int32_t i = 0; i < merge.partialCount; ++i) {
            const __gm__ GbsaMetadata::DecodeSchedule& entry = GbsaFd::DecodeEntry(meta, merge.firstCore + i);
            if (!GbsaFd::ValidDecodeEntry(entry, meta->saTotalTaskNum, maxBlocks) ||
                merge.baseTask < entry.baseTaskStart || merge.baseTask >= entry.baseTaskEnd) {
                return false;
            }
        }
        return true;
    }

    template <class Element>
    static __aicore__ inline void CopyRowsToGm(const AscendC::GlobalTensor<Element>& dst,
                                               const AscendC::LocalTensor<Element>& src, uint32_t rows,
                                               uint32_t elements, uint64_t dstStride, uint32_t srcStride)
    {
        // The UB row is padded to one complete 32-byte block by DataCopyPad.
        const uint32_t rowBytes = elements * sizeof(Element);
        const uint64_t gapBytes = (dstStride - elements) * sizeof(Element);
        if (gapBytes <= 0xffffffffULL) {
            AscendC::DataCopyPad(dst, src,
                                 AscendC::DataCopyExtParams(rows, rowBytes, 0U, static_cast<uint32_t>(gapBytes), 0U));
        } else {
            for (uint32_t row = 0; row < rows; ++row) {
                AscendC::DataCopyPad(dst[row * dstStride], src[row * srcStride],
                                     AscendC::DataCopyExtParams(1U, rowBytes, 0U, 0U, 0U));
            }
        }
    }

    static __simd_vf__ inline void PackLseRows(__ubuf__ float* dest, __ubuf__ float* source, uint32_t rows)
    {
        using namespace AscendC::Reg;
        RegTensor<float> lse;
        MaskReg block = CreateMask<float, MaskPattern::VL8>();
        for (uint32_t row = 0; row < rows; ++row) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(lse, source + row);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dest + row * BLOCK_FLOATS, lse, block);
        }
    }

    static __simd_vf__ inline void PrepareWeights(__ubuf__ float* lse, __ubuf__ float* weights,
                                                  __ubuf__ float* mergedLse, uint32_t splitCount, uint32_t rows)
    {
        using namespace AscendC::Reg;
        static constexpr LnSpecificMode lnMode = {MaskMergeMode::ZEROING, AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE};
        MaskReg loadMask = CreateMask<float, MaskPattern::VL8>();
        MaskReg mask = UpdateMask<float>(rows);
        RegTensor<float> maximum;
        RegTensor<float> partial;
        RegTensor<float> terms;
        RegTensor<float> sum;
        Duplicate(maximum, EMPTY_LSE);
        Duplicate(sum, 0.0F);
        for (uint32_t split = 0U; split < splitCount; ++split) {
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(partial, lse + split * BLOCK_FLOATS, 1U, loadMask);
            Max(maximum, maximum, partial, mask);
        }
        for (uint32_t split = 0U; split < splitCount; ++split) {
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(partial, lse + split * BLOCK_FLOATS, 1U, loadMask);
            FusedExpSub(terms, partial, maximum, mask);
            Add(sum, sum, terms, mask);
        }
        if constexpr (!IsShort || OUTPUT_LSE) {
            RegTensor<float> total;
            Ln<float, &lnMode>(total, sum, mask);
            Add(total, total, maximum, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(mergedLse, total, mask);
        }
        for (uint32_t split = 0U; split < splitCount; ++split) {
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(partial, lse + split * BLOCK_FLOATS, 1U, loadMask);
            FusedExpSub(terms, partial, maximum, mask);
            Div(terms, terms, sum, mask);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(weights + split * BLOCK_FLOATS, terms, mask);
        }
    }

    static __simd_vf__ inline void Accumulate(__ubuf__ float* acc, __ubuf__ float* partial, __ubuf__ float* weight,
                                              uint32_t rows, uint32_t dim, uint32_t stride)
    {
        using namespace AscendC::Reg;
        RegTensor<float> weightReg, partialReg, accReg;
        for (uint32_t row = 0U; row < rows; ++row) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weightReg, weight + row);
            const uint32_t base = row * stride;
            uint32_t remaining = dim;
            for (uint32_t col = 0U; col < dim; col += VECTOR_FLOATS) {
                MaskReg mask = UpdateMask<float>(remaining);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(partialReg, partial + base + col, 1U, mask);
                LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(accReg, acc + base + col, 1U, mask);
                Mul(partialReg, partialReg, weightReg, mask);
                Add(accReg, accReg, partialReg, mask);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(acc + base + col, accReg, mask);
            }
        }
    }

    AscendC::LocalTensor<float> partialLse_;
    AscendC::LocalTensor<float> weights_;
    AscendC::LocalTensor<float> partialO_;
    AscendC::LocalTensor<float> acc_;
    AscendC::LocalTensor<ElementO> out_;
    AscendC::LocalTensor<float> lse_;
};
#endif

} // namespace GbsaKernelArch92

#endif // GBSA_FD_COMBINE_ARCH92_H
