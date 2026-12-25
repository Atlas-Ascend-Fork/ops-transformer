/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_FD_COMBINE_ARCH35_H
#define GBSA_FD_COMBINE_ARCH35_H

#include "kernel_operator.h"
#include "../generic_block_sparse_attention_fd_utils.h"
#include "gbsa_layout_utils.hpp"

namespace GbsaKernelArch35 {
namespace GbsaCombineVF {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr float EMPTY_LSE = -3.402823466e+38F;
constexpr uint32_t LANES = 64U;
constexpr CastTrait OUTPUT_RINT = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Each lane owns a Q head row. Compute unnormalized exp(lse - max) once and keep 1 / sum for final scaling.
template <bool WriteLse, bool PackLse>
__simd_vf__ inline void PrepareWeights(__ubuf__ float* weights, __ubuf__ float* invSum, __ubuf__ float* outLse,
                                       __ubuf__ float* lse, uint32_t splits, uint32_t rows, uint32_t stride)
{
    MaskReg mask = UpdateMask<float>(rows);
    MaskReg valid;
    RegTensor<float> x, maximum, sum, value, scale, zero, one, empty;
    Duplicate(zero, 0.0F);
    Duplicate(one, 1.0F);
    Duplicate(maximum, EMPTY_LSE);
    for (uint32_t s = 0; s < splits; ++s) {
        LoadAlign(x, lse + s * stride);
        Max(maximum, maximum, x, mask);
    }
    Duplicate(sum, 0.0F);
    for (uint32_t s = 0; s < splits; ++s) {
        LoadAlign(x, lse + s * stride);
        Compares<float, CMPMODE::GT>(valid, x, EMPTY_LSE, mask);
        Sub(value, x, maximum, mask);
        Exp(value, value, mask);
        Select(value, value, zero, valid);
        StoreAlign(weights + s * stride, value, mask);
        Add(sum, sum, value, mask);
    }
    Compares<float, CMPMODE::GT>(valid, sum, 0.0F, mask);
    Select(sum, sum, one, valid);
    Div(scale, one, sum, mask);
    StoreAlign(invSum, scale, mask);
    if constexpr (WriteLse) {
        Duplicate(empty, EMPTY_LSE);
        Ln(sum, sum, mask);
        Add(sum, sum, maximum, mask);
        Select(sum, sum, empty, valid);
        if constexpr (PackLse) {
            RegTensor<uint32_t> indices;
            Arange(reinterpret_cast<RegTensor<int32_t>&>(indices), 0);
            Muls(indices, indices, uint32_t(8), mask);
            Scatter(outLse, sum, indices, mask);
        } else {
            StoreAlign(outLse, sum, mask);
        }
    }
}

// Keep all D channels in vector registers across a full split stage and fuse the final scale + cast on the last stage.
template <typename ElementO, uint32_t FixedDim, bool First, bool Last>
__simd_vf__ inline void AccumulateFixed(__ubuf__ ElementO* out, __ubuf__ float* acc, __ubuf__ float* stage,
                                        __ubuf__ float* weights, __ubuf__ float* invSum, uint32_t rows, uint32_t stride,
                                        uint32_t batch)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    const uint32_t splitElems = rows * FixedDim;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w, x0, x1, x2, x3, a0, a1, a2, a3;
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t rowBase = row * FixedDim;
        if constexpr (First) {
            Duplicate(a0, 0.0F);
            if constexpr (FixedDim >= 128U) {
                Duplicate(a1, 0.0F);
            }
            if constexpr (FixedDim >= 192U) {
                Duplicate(a2, 0.0F);
            }
            if constexpr (FixedDim >= 256U) {
                Duplicate(a3, 0.0F);
            }
        } else {
            LoadAlign(a0, acc + rowBase + 0U);
            if constexpr (FixedDim >= 128U) {
                LoadAlign(a1, acc + rowBase + 64U);
            }
            if constexpr (FixedDim >= 192U) {
                LoadAlign(a2, acc + rowBase + 128U);
            }
            if constexpr (FixedDim >= 256U) {
                LoadAlign(a3, acc + rowBase + 192U);
            }
        }
        for (uint32_t k = 0U; k < batch; ++k) {
            const uint32_t offset = k * splitElems + rowBase;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(w, weights + k * stride + row);
            LoadAlign(x0, stage + offset + 0U);
            if constexpr (FixedDim >= 128U) {
                LoadAlign(x1, stage + offset + 64U);
            }
            if constexpr (FixedDim >= 192U) {
                LoadAlign(x2, stage + offset + 128U);
            }
            if constexpr (FixedDim >= 256U) {
                LoadAlign(x3, stage + offset + 192U);
            }
            MulAddDst(a0, x0, w, all);
            if constexpr (FixedDim >= 128U) {
                MulAddDst(a1, x1, w, all);
            }
            if constexpr (FixedDim >= 192U) {
                MulAddDst(a2, x2, w, all);
            }
            if constexpr (FixedDim >= 256U) {
                MulAddDst(a3, x3, w, all);
            }
        }
        if constexpr (Last) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(w, invSum + row);
            Mul(a0, a0, w, all);
            if constexpr (FixedDim >= 128U) {
                Mul(a1, a1, w, all);
            }
            if constexpr (FixedDim >= 192U) {
                Mul(a2, a2, w, all);
            }
            if constexpr (FixedDim >= 256U) {
                Mul(a3, a3, w, all);
            }
            if constexpr (AscendC::IsSameType<ElementO, float>::value) {
                StoreAlign(out + rowBase + 0U, a0, all);
                if constexpr (FixedDim >= 128U) {
                    StoreAlign(out + rowBase + 64U, a1, all);
                }
                if constexpr (FixedDim >= 192U) {
                    StoreAlign(out + rowBase + 128U, a2, all);
                }
                if constexpr (FixedDim >= 256U) {
                    StoreAlign(out + rowBase + 192U, a3, all);
                }
            } else {
                RegTensor<ElementO> r0, r1, r2, r3;
                Cast<ElementO, float, OUTPUT_RINT>(r0, a0, all);
                if constexpr (FixedDim >= 128U) {
                    Cast<ElementO, float, OUTPUT_RINT>(r1, a1, all);
                }
                if constexpr (FixedDim >= 192U) {
                    Cast<ElementO, float, OUTPUT_RINT>(r2, a2, all);
                }
                if constexpr (FixedDim >= 256U) {
                    Cast<ElementO, float, OUTPUT_RINT>(r3, a3, all);
                }
                StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + rowBase + 0U, r0, all);
                if constexpr (FixedDim >= 128U) {
                    StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + rowBase + 64U, r1, all);
                }
                if constexpr (FixedDim >= 192U) {
                    StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + rowBase + 128U, r2, all);
                }
                if constexpr (FixedDim >= 256U) {
                    StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + rowBase + 192U, r3, all);
                }
            }
        } else {
            StoreAlign(acc + rowBase + 0U, a0, all);
            if constexpr (FixedDim >= 128U) {
                StoreAlign(acc + rowBase + 64U, a1, all);
            }
            if constexpr (FixedDim >= 192U) {
                StoreAlign(acc + rowBase + 128U, a2, all);
            }
            if constexpr (FixedDim >= 256U) {
                StoreAlign(acc + rowBase + 192U, a3, all);
            }
        }
    }
}

// A stage holds up to batch tightly packed [rows, colStride] partials.
template <typename ElementO, bool HasTail, bool First, bool Last>
__simd_vf__ inline void AccumulateDynamic(__ubuf__ ElementO* out, __ubuf__ float* acc, __ubuf__ float* stage,
                                          __ubuf__ float* weights, __ubuf__ float* invSum, uint32_t rows,
                                          uint32_t stride, uint32_t batch, uint32_t dim, uint32_t paddedStride)
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    const uint32_t colStride = HasTail ? paddedStride : dim;
    const uint32_t fullCols = dim / LANES * LANES;
    const uint32_t splitElems = rows * colStride;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg tailMask, storeMask;
    RegTensor<float> a, x, w, inv, zero;
    if constexpr (HasTail) {
        uint32_t tailCols = dim - fullCols;
        uint32_t paddedCols = colStride - fullCols;
        tailMask = UpdateMask<float>(tailCols);
        storeMask = UpdateMask<float>(paddedCols);
        Duplicate(zero, 0.0F);
    }
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t rowBase = row * colStride;
        if constexpr (Last) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inv, invSum + row);
        }
        for (uint32_t col = 0U; col < fullCols; col += LANES) {
            const uint32_t offset = rowBase + col;
            if constexpr (First) {
                Duplicate(a, 0.0F);
            } else {
                LoadAlign(a, acc + offset);
            }
            for (uint32_t k = 0U; k < batch; ++k) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(w, weights + k * stride + row);
                LoadAlign(x, stage + k * splitElems + offset);
                MulAddDst(a, x, w, all);
            }
            if constexpr (Last) {
                Mul(a, a, inv, all);
                if constexpr (!HasTail) {
                    if constexpr (AscendC::IsSameType<ElementO, float>::value) {
                        StoreAlign(out + offset, a, all);
                    } else {
                        RegTensor<ElementO> r;
                        Cast<ElementO, float, OUTPUT_RINT>(r, a, all);
                        StoreAlign<ElementO, StoreDist::DIST_PACK_B32>(out + offset, r, all);
                    }
                } else {
                    StoreAlign(acc + offset, a, all);
                }
            } else {
                StoreAlign(acc + offset, a, all);
            }
        }
        if constexpr (HasTail) {
            const uint32_t offset = rowBase + fullCols;
            if constexpr (First) {
                Duplicate(a, 0.0F);
            } else {
                LoadAlign(a, acc + offset);
            }
            for (uint32_t k = 0U; k < batch; ++k) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(w, weights + k * stride + row);
                LoadAlign(x, stage + k * splitElems + offset);
                MulAddDst(a, x, w, tailMask);
            }
            if constexpr (Last) {
                Mul(a, a, inv, tailMask);
            }
            // Cast consumes the padded row. Zero only its padding, never the following row.
            Select(a, a, zero, tailMask);
            StoreAlign(acc + offset, a, storeMask);
        }
    }
}
} // namespace GbsaCombineVF

namespace GbsaCombineLayout {
constexpr uint32_t MAX_ROWS = 32U;

__aicore__ inline constexpr uint32_t RowCapacity(uint32_t dim)
{
    return dim <= 256U ? MAX_ROWS : MAX_ROWS / 2U;
}

template <uint32_t Dim>
struct Shape {
    static constexpr uint32_t dim = Dim;
    static constexpr uint32_t colStride = AlignUp(Dim, 16U);
    static constexpr uint32_t rowCap = RowCapacity(Dim);
};

template <>
struct Shape<0U> {
    __aicore__ Shape(uint32_t headDim)
        : dim(headDim),
          colStride(AlignUp(headDim, 16U)),
          rowCap(RowCapacity(headDim))
    {}

    uint32_t dim;
    uint32_t colStride;
    uint32_t rowCap;
};
} // namespace GbsaCombineLayout

template <typename ElementO, class Resource, bool OutputLse, Format QFormat, bool IsUnion = false,
          uint32_t FixedDim = 0U>
class GbsaFdCombineArch35 {
    using Tiling = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;
    using Shape = GbsaCombineLayout::Shape<FixedDim>;
    static constexpr uint32_t BLOCK_FLOATS = 8U;
    static constexpr bool FAST_FIXED = FixedDim != 0U && FixedDim <= 256U && (FixedDim % GbsaCombineVF::LANES == 0U);
    // Events 0/1 follow the two partial-O stages. Event 2 orders LSE loads and drains output stores.
    static constexpr auto STATS_EVENT = EVENT_ID2;

    struct Context {
        const Tiling& tiling;
        uint32_t partialRows;
        AscendC::GlobalTensor<float>& partialLse;
        AscendC::GlobalTensor<float>& partialO;
        AscendC::GlobalTensor<ElementO>& output;
        AscendC::GlobalTensor<float>& lse;
        bool writeLse;
    };

    struct TileWork {
        BatchSeqInfo qSeq;
        uint32_t qUnit;
        uint32_t token;
        uint32_t kvHead;
        uint32_t bank;
        uint32_t localRow;
        uint32_t row;
        uint32_t rows;
    };

    template <class T>
    __aicore__ static inline __ubuf__ T* Ptr(const AscendC::LocalTensor<T>& t)
    {
        return reinterpret_cast<__ubuf__ T*>(t.GetPhyAddr());
    }

public:
    // Dynamic-width callers supply the tiling dimension. A fixed Shape carries its dimension in the type.
    __aicore__ explicit GbsaFdCombineArch35(Resource& resource, Shape shape = {})
        : shape_(shape)
    {
        constexpr uint32_t statsBytes =
            GbsaCombineLayout::MAX_ROWS * GbsaMetadata::MAX_FD_PARTIAL_PER_BASE_TASK * sizeof(float);
        constexpr uint32_t packedBytes = GbsaCombineLayout::MAX_ROWS * BLOCK_FLOATS * sizeof(float);
        constexpr uint32_t invSumBytes = GbsaCombineVF::LANES * sizeof(float);
        constexpr uint32_t accOffset = 2U * statsBytes + packedBytes + invSumBytes;
        // Each tile has at most 8192 elements. Including a 256-byte tail load, the last stage ends within 189952 B.
        const uint32_t elems = shape_.rowCap * shape_.colStride;
        const uint32_t outOffset = accOffset + elems * sizeof(float);
        const uint32_t stageOffset = outOffset + elems * sizeof(ElementO);
        lse_ = resource.ubBuf.template GetBufferByByte<float>(0);
        weight_ = resource.ubBuf.template GetBufferByByte<float>(statsBytes);
        outLse_ = resource.ubBuf.template GetBufferByByte<float>(2U * statsBytes);
        invSum_ = resource.ubBuf.template GetBufferByByte<float>(2U * statsBytes + packedBytes);
        acc_ = resource.ubBuf.template GetBufferByByte<float>(accOffset);
        out_ = resource.ubBuf.template GetBufferByByte<ElementO>(outOffset);
        stage_[0] = resource.ubBuf.template GetBufferByByte<float>(stageOffset);
        stage_[1] = resource.ubBuf.template GetBufferByByte<float>(stageOffset + 2U * elems * sizeof(float));
    }

    template <class CuTensor, class UsedTensor>
    __aicore__ inline void Run(__gm__ const GbsaMetadata::CombineSchedule* records, uint32_t tasks, const Tiling* td,
                               AscendC::GlobalTensor<float>& partialLse, AscendC::GlobalTensor<float>& partialO,
                               AscendC::GlobalTensor<ElementO>& output, AscendC::GlobalTensor<float>& lse, CuTensor& cu,
                               UsedTensor& used, bool hasUsed, bool writeLse = OutputLse)
    {
        if (tasks == 0U) {
            return;
        }
        AscendC::SetAtomicNone();
        AscendC::SetMaskNorm();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        const uint32_t cores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
        const uint32_t unit = IsUnion ? td->blockShapeX : 1U;
        const Context ctx{*td, td->groupSize * unit, partialLse, partialO, output, lse, writeLse};
        const uint32_t maxBankRows = FirstBankRows(ctx.partialRows);
        const uint32_t tile = Min(shape_.rowCap, CeilDiv(tasks * ctx.partialRows, cores));
        const uint32_t tiles0 = CeilDiv(maxBankRows, tile);
        const uint32_t tiles = tiles0 + CeilDiv(ctx.partialRows - maxBankRows, tile);
        const uint32_t totalWork = tasks * tiles;
        for (uint32_t work = AscendC::GetBlockIdx(); work < totalWork; work += cores) {
            const auto& schedule = records[work / tiles];
            const uint32_t baseTask = static_cast<uint32_t>(schedule.baseTask);
            TileWork tileWork{};
            tileWork.qUnit = baseTask / td->kvHeads;
            tileWork.kvHead = baseTask % td->kvHeads;
            uint32_t validRows = ctx.partialRows;
            if constexpr (IsUnion) {
                LocateQUnit(tileWork.qUnit, *td, cu, used, hasUsed, unit, tileWork, validRows);
            }
            const uint32_t within = work % tiles;
            tileWork.bank = within < tiles0 ? 0U : 1U;
            tileWork.localRow = (within - tileWork.bank * tiles0) * tile;
            const uint32_t bank0Rows = IsUnion ? FirstBankRows(validRows) : maxBankRows;
            const uint32_t bankRows = tileWork.bank == 0U ? bank0Rows : validRows - bank0Rows;
            if constexpr (IsUnion) {
                if (tileWork.localRow >= bankRows) {
                    continue; // A short final Q unit can leave tiles in either bank empty.
                }
            }
            tileWork.row = tileWork.bank * bank0Rows + tileWork.localRow;
            tileWork.rows = Min(tile, bankRows - tileWork.localRow);
            ReduceOneTile(ctx, tileWork, schedule, cu, used, hasUsed, work + cores < totalWork);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ static inline uint32_t FirstBankRows(uint32_t rows)
    {
        if constexpr (IsUnion) {
            return Min(rows, AlignUp(rows, 32U) / 2U);
        }
        return (rows + 1U) / 2U;
    }

    template <class CuTensor, class UsedTensor>
    __aicore__ static inline void LocateQUnit(uint32_t qUnit, const Tiling& td, CuTensor& cu, UsedTensor& used,
                                              bool hasUsed, uint32_t unit, TileWork& tile, uint32_t& validRows)
    {
        for (uint32_t batch = 0U; batch < td.batch; ++batch) {
            ReadBatchSeqInfo<QFormat>(cu, used, hasUsed, batch, tile.qSeq, td.qSeqCapacity);
            const uint32_t units = IsUnion ? CeilDiv(tile.qSeq.actualLen, unit) : tile.qSeq.actualLen;
            if (qUnit < units) {
                tile.token = qUnit * unit;
                if constexpr (IsUnion) {
                    validRows = Min(unit, tile.qSeq.actualLen - tile.token) * td.groupSize;
                }
                return;
            }
            qUnit -= units;
        }
        // Record IDs are validated at admission. Exhaustion means the Q lengths do not match the metadata.
        AscendC::Trap();
    }

    template <class CuTensor, class UsedTensor>
    __aicore__ inline void ReduceOneTile(const Context& ctx, TileWork& tile,
                                         __gm__ const GbsaMetadata::CombineSchedule& schedule, CuTensor& cu,
                                         UsedTensor& used, bool hasUsed, bool hasNext)
    {
        const uint32_t first = static_cast<uint32_t>(schedule.partialStart);
        const uint32_t count = static_cast<uint32_t>(schedule.partialCount);
        const uint32_t rows = tile.rows;
        const uint32_t stride = AlignUp(rows, BLOCK_FLOATS);
        const uint32_t h = ctx.tiling.fdLseSubStride;
        const uint64_t lseOffset = (static_cast<uint64_t>(first) * 2U + tile.bank) * h + tile.localRow;
        AscendC::DataCopyPad(
            lse_, ctx.partialLse[lseOffset],
            AscendC::DataCopyExtParams(count, rows * sizeof(float), (2U * h - rows) * sizeof(float), 0, 0),
            AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(STATS_EVENT);
        const uint32_t maxStageSplits = (2U * shape_.rowCap) / rows;
        const uint32_t stageSplits =
            count * rows <= shape_.rowCap ? count : Min(maxStageSplits, Max(2U, CeilDiv(count, 2U)));
        LoadGroup(0U, ctx.partialO, first, tile.row, rows, ctx.partialRows, Min(stageSplits, count));
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(STATS_EVENT);
        if constexpr (OutputLse) {
            if (ctx.writeLse) {
                GbsaCombineVF::PrepareWeights<true, IsUnion || QFormat != Format::TND>(
                    Ptr(weight_), Ptr(invSum_), Ptr(outLse_), Ptr(lse_), count, rows, stride);
            } else {
                GbsaCombineVF::PrepareWeights<false, false>(Ptr(weight_), Ptr(invSum_), Ptr(outLse_), Ptr(lse_), count,
                                                            rows, stride);
            }
        } else {
            GbsaCombineVF::PrepareWeights<false, false>(Ptr(weight_), Ptr(invSum_), Ptr(outLse_), Ptr(lse_), count,
                                                        rows, stride);
        }
        uint32_t slot = 0U;
        for (uint32_t s = 0U; s < count; s += stageSplits, slot ^= 1U) {
            const uint32_t batch = Min(stageSplits, count - s);
            const uint32_t next = s + stageSplits;
            if (next < count) {
                if (s != 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot ^ 1U);
                }
                LoadGroup(slot ^ 1U, ctx.partialO, first + next, tile.row, rows, ctx.partialRows,
                          Min(stageSplits, count - next));
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
            auto* out = Ptr(out_);
            auto* acc = Ptr(acc_);
            auto* stage = Ptr(stage_[slot]);
            auto* weights = Ptr(weight_) + s * stride;
            auto* invSum = Ptr(invSum_);
            const bool firstBatch = s == 0U;
            const bool lastBatch = next >= count;
            if (firstBatch) {
                if (lastBatch) {
                    RunAccumulate<true, true>(out, acc, stage, weights, invSum, rows, stride, batch);
                } else {
                    RunAccumulate<true, false>(out, acc, stage, weights, invSum, rows, stride, batch);
                }
            } else if (lastBatch) {
                RunAccumulate<false, true>(out, acc, stage, weights, invSum, rows, stride, batch);
            } else {
                RunAccumulate<false, false>(out, acc, stage, weights, invSum, rows, stride, batch);
            }
            if (s + 2U * stageSplits < count) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
            }
        }
        Store(ctx, tile, cu, used, hasUsed, hasNext);
    }

    template <bool First, bool Last>
    __aicore__ inline void RunAccumulate(__ubuf__ ElementO* out, __ubuf__ float* acc, __ubuf__ float* stage,
                                         __ubuf__ float* weights, __ubuf__ float* invSum, uint32_t rows,
                                         uint32_t stride, uint32_t batch) const
    {
        if constexpr (FAST_FIXED) {
            GbsaCombineVF::AccumulateFixed<ElementO, FixedDim, First, Last>(out, acc, stage, weights, invSum, rows,
                                                                            stride, batch);
        } else if constexpr (FixedDim != 0U) {
            GbsaCombineVF::AccumulateDynamic<ElementO, (FixedDim % GbsaCombineVF::LANES != 0U), First, Last>(
                out, acc, stage, weights, invSum, rows, stride, batch, FixedDim, shape_.colStride);
        } else if (shape_.dim % GbsaCombineVF::LANES == 0U) {
            GbsaCombineVF::AccumulateDynamic<ElementO, false, First, Last>(out, acc, stage, weights, invSum, rows,
                                                                           stride, batch, shape_.dim, shape_.colStride);
        } else {
            GbsaCombineVF::AccumulateDynamic<ElementO, true, First, Last>(out, acc, stage, weights, invSum, rows,
                                                                          stride, batch, shape_.dim, shape_.colStride);
        }
    }

    __aicore__ static inline uint32_t Min(uint32_t x, uint32_t y)
    {
        return x < y ? x : y;
    }
    __aicore__ static inline uint32_t Max(uint32_t x, uint32_t y)
    {
        return x > y ? x : y;
    }
    __aicore__ static inline uint32_t CeilDiv(uint32_t x, uint32_t y)
    {
        return (x + y - 1U) / y;
    }

    __aicore__ inline void LoadGroup(uint32_t slot, AscendC::GlobalTensor<float>& src, uint32_t first, uint32_t row,
                                     uint32_t rows, uint32_t partialRows, uint32_t count)
    {
        const uint64_t offset = (static_cast<uint64_t>(first) * partialRows + row) * shape_.colStride;
        AscendC::DataCopyPad(stage_[slot], src[offset],
                             AscendC::DataCopyExtParams(
                                 count, rows * shape_.colStride * sizeof(float),
                                 static_cast<int64_t>(partialRows - rows) * shape_.colStride * sizeof(float), 0, 0),
                             AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
    }

    // DataCopyPad advances the UB source by AlignUp(dim * 2, 32) bytes per row.
    __aicore__ inline void StoreHeads(const Context& ctx, const BatchSeqInfo& seq, uint32_t token, uint32_t head,
                                      uint32_t ubRow, uint32_t rows)
    {
        const uint32_t heads = ctx.tiling.numHeads;
        const uint64_t offset = GetTensorOffset<QFormat>(seq, token, head, heads, shape_.dim);
        const int64_t headStride = GbsaLayoutHelper<QFormat>::HeadStride(seq.storageLen, shape_.dim);
        AscendC::DataCopyPad(ctx.output[offset], out_[ubRow * shape_.colStride],
                             AscendC::DataCopyExtParams(rows, shape_.dim * sizeof(ElementO), 0,
                                                        (headStride - shape_.dim) * sizeof(ElementO), 0));
        if constexpr (OutputLse) {
            if (ctx.writeLse) {
                const uint64_t lseOffset = GetLseOffset<QFormat>(seq, token, head, heads);
                if constexpr (!IsUnion && QFormat == Format::TND) {
                    AscendC::DataCopyPad(ctx.lse[lseOffset], outLse_,
                                         AscendC::DataCopyExtParams(1, rows * sizeof(float), 0, 0, 0));
                } else {
                    const int64_t gap = QFormat == Format::TND ? 0 : static_cast<int64_t>(seq.storageLen - 1U);
                    AscendC::DataCopyPad(ctx.lse[lseOffset], outLse_[ubRow * BLOCK_FLOATS],
                                         AscendC::DataCopyExtParams(rows, sizeof(float), 0, gap * sizeof(float), 0));
                }
            }
        }
    }

    template <class CuTensor, class UsedTensor>
    __aicore__ inline void Store(const Context& ctx, TileWork& tile, CuTensor& cu, UsedTensor& used, bool hasUsed,
                                 bool hasNext)
    {
        if constexpr (!FAST_FIXED) {
            if (shape_.dim % GbsaCombineVF::LANES != 0U) {
                constexpr auto round = AscendC::IsSameType<ElementO, bfloat16_t>::value ?
                                           AscendC::RoundMode::CAST_RINT :
                                           AscendC::RoundMode::CAST_NONE;
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out_, acc_, round, tile.rows * shape_.colStride);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(STATS_EVENT);
        if constexpr (!IsUnion) {
            // Overlap scalar GM lookup of Q sequence coordinates with vector combine.
            uint32_t unusedRows = ctx.partialRows;
            LocateQUnit(tile.qUnit, ctx.tiling, cu, used, hasUsed, 1U, tile, unusedRows);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(STATS_EVENT);
        const uint32_t group = ctx.tiling.groupSize;
        const uint32_t firstHead = tile.kvHead * group;
        if constexpr (IsUnion) {
            // The rows of a Union tile may cross a token boundary or start halfway through a head group.
            for (uint32_t r = 0; r < tile.rows;) {
                const uint32_t headInGroup = (tile.row + r) % group;
                const uint32_t span = QFormat == Format::TND && ctx.tiling.kvHeads == 1U ?
                                          tile.rows - r :
                                          Min(tile.rows - r, group - headInGroup);
                StoreHeads(ctx, tile.qSeq, tile.token + (tile.row + r) / group, firstHead + headInGroup, r, span);
                r += span;
            }
        } else {
            StoreHeads(ctx, tile.qSeq, tile.token, firstHead + tile.row, 0U, tile.rows);
        }
        if (hasNext) {
            // Drain this work before its statistics, accumulator and output are recycled.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(STATS_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(STATS_EVENT);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(STATS_EVENT);
        }
    }

    Shape shape_;
    AscendC::LocalTensor<float> lse_, weight_, outLse_, invSum_, acc_, stage_[2];
    AscendC::LocalTensor<ElementO> out_;
};

} // namespace GbsaKernelArch35

#endif // GBSA_FD_COMBINE_ARCH35_H
