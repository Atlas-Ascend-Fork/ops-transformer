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
 * \file qsag_vector_engine.h
 * \brief AIV side of arch22 QSAG: Pre/Post, Gather/Scatter, row statistics and P/dS.
 */
#ifndef ATTENTION_QSAG_VECTOR_ENGINE_ARCH22_H
#define ATTENTION_QSAG_VECTOR_ENGINE_ARCH22_H

#include "qsag_common_arch22.h"
#include "qsag_probability.h"

namespace QSAG {

template <typename T, typename Tiling, bool deterministic>
class VectorEngine {
public:
    __aicore__ inline void Init(TPipe* pipe, const QsagParams& params)
    {
        // UB：score/grad 单缓冲（每 AIV 只持有自己的半行）、LSE/Di 双槽、
        // P/dS 连续 ND 输出（arch22 无 A5 的 NZ 队列间隔）和索引缓存。
        const uint32_t matrixBytes = params.vectorRows * params.kvTileSize * sizeof(float);
        const uint32_t rowStatsBytes = params.vectorRows * BLOCK_BYTES;
        const uint32_t probabilityBytes = params.vectorRows * params.kvTileSize * sizeof(T);
        const uint32_t indexBytes = AlignBytes(params.kvTileSize / params.blockSize * sizeof(int32_t));
        const uint32_t rowWidth =
            params.headDimAligned >= params.valueDimAligned ? params.headDimAligned : params.valueDimAligned;
        const uint32_t inputRowBytes = TRANSFER_ROWS * rowWidth * sizeof(T);
        const uint32_t floatRowBytes = TRANSFER_ROWS * rowWidth * sizeof(float);
        const uint32_t rowScratchBytes = 2 * inputRowBytes + 2 * floatRowBytes + TRANSFER_ROWS * BLOCK_BYTES;
        const uint32_t stagingBytes = params.transferElements * sizeof(float);
        constexpr uint32_t broadcastBytes = deterministic ? 0 : VEC_ROW_SEGMENT * sizeof(float);
        // 三段流水的 task 槽各自保留索引直到 Scatter 消费；大 G 组退回单槽以守住 192KiB UB。
        const uint32_t indexSlots = params.groupRows <= 32 ? PIPELINE_STAGES : 1;
        // 容量核算（910B UB 192KiB）：vectorRows 随 gcap 缩放，G=33~64 档（staging 2x64KiB）
        // 最紧约 191KiB；G<=32 约 166KiB，G=65~128 约 177KiB，G>128（Ktile=64）约 133KiB。
        const uint32_t ubBytes = 2 * matrixBytes + SLOT_COUNT * rowStatsBytes + 2 * probabilityBytes +
                                 indexSlots * indexBytes + rowScratchBytes + 2 * stagingBytes + 2 * broadcastBytes;
        pipe->InitBuffer(ubBuffer_, ubBytes);
        uint32_t offset = 0;
        score_ = TakeUb<float>(matrixBytes, offset);
        grad_ = TakeUb<float>(matrixBytes, offset);
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            rowStatsLocal_[slot] = TakeUb<float>(rowStatsBytes, offset);
        }
        probabilityNd_ = TakeUb<T>(probabilityBytes, offset);
        dsProbabilityNd_ = TakeUb<T>(probabilityBytes, offset);
        for (uint32_t slot = 0; slot < indexSlots; ++slot) {
            indicesLocal_[slot] = TakeUb<int32_t>(indexBytes, offset);
        }
        inputRowLocal_ = TakeUb<T>(inputRowBytes, offset);
        dOutRowLocal_ = TakeUb<T>(inputRowBytes, offset);
        floatRowLocal0_ = TakeUb<float>(floatRowBytes, offset);
        floatRowLocal1_ = TakeUb<float>(floatRowBytes, offset);
        diPerRowLocal_ = TakeUb<float>(TRANSFER_ROWS * BLOCK_BYTES, offset);
        gatherStaging0_ = TakeUb<float>(2 * stagingBytes, offset);
        gatherStaging1_ = gatherStaging0_[params.transferElements];
        if constexpr (!deterministic) {
            lseBroadcast_ = TakeUb<float>(broadcastBytes, offset);
            diBroadcast_ = TakeUb<float>(broadcastBytes, offset);
        }
    }

    __aicore__ inline void Pre(QsagContext<T, Tiling>& ctx)
    {
        const QsagParams& params = ctx.params;
        if constexpr (deterministic) {
            // Tiling places dQ, dK and dV consecutively, including alignment gaps, before MM4.
            const uint64_t count = (ctx.tiling->mm4Offset - ctx.tiling->dqOffset) / sizeof(float);
            ZeroWorkspace(ctx.dQueryWorkspace, count, params);
        } else {
            ZeroWorkspace(ctx.dQueryWorkspace, params.totalQueryTokens * ctx.tiling->qHeadNum * params.headDimAligned,
                          params);
            ZeroWorkspace(ctx.dKeyWorkspace, params.totalKvTokens * ctx.tiling->kvHeadNum * params.headDimAligned,
                          params);
            ZeroWorkspace(ctx.dValueWorkspace, params.totalKvTokens * ctx.tiling->kvHeadNum * params.valueDimAligned,
                          params);
        }
        const uint64_t totalRows = params.totalQueryTokens * ctx.tiling->qHeadNum;
        for (uint64_t row = params.globalAivIndex * TRANSFER_ROWS; row < totalRows;
             row += ctx.tiling->cubeCoreNum * AIV_PER_CUBE * TRANSFER_ROWS) {
            const uint32_t rows = Min(TRANSFER_ROWS, totalRows - row);
            // The flattened row and Di follow the actual Q layout; LSE uses its own layout.
            ReadRow(inputRowLocal_, ctx.attentionOut, row * params.valueDim, rows, params.valueDim,
                    params.valueDimAligned);
            ReadRow(dOutRowLocal_, ctx.dOut, row * params.valueDim, rows, params.valueDim, params.valueDimAligned);
            const uint32_t elements = rows * params.valueDimAligned;
            Cast(floatRowLocal0_, inputRowLocal_, RoundMode::CAST_NONE, elements);
            Cast(floatRowLocal1_, dOutRowLocal_, RoundMode::CAST_NONE, elements);
            Mul(floatRowLocal0_, floatRowLocal0_, floatRowLocal1_, elements);
            if constexpr (deterministic) {
                ReduceDiRowsDeterministic(rows, params);
            } else {
                ReduceDiRows(rows, params.valueDimAligned);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(ctx.di[row * FLOATS_PER_BLOCK], diPerRowLocal_, rows * FLOATS_PER_BLOCK);
            if (params.valueDim != params.valueDimAligned) {
                DataCopy(ctx.dOutPadded[row * params.valueDimAligned], dOutRowLocal_, elements);
            }
            if (params.headDim != params.headDimAligned) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                ReadRow(inputRowLocal_, ctx.query, row * params.headDim, rows, params.headDim, params.headDimAligned);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(ctx.queryPadded[row * params.headDimAligned], inputRowLocal_, rows * params.headDimAligned);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        ZeroGmPadding(ctx);
        PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<false>();
    }

    __aicore__ inline void Post(QsagContext<T, Tiling>& ctx)
    {
        const QsagParams& params = ctx.params;
        PostTensor(ctx, ctx.dQuery, ctx.dQueryWorkspace, params.totalQueryTokens * ctx.tiling->qHeadNum,
                   ctx.tiling->softmaxScale, params.headDim, params.headDimAligned);
        PostTensor<deterministic>(ctx, ctx.dKey, ctx.dKeyWorkspace, params.totalKvTokens * ctx.tiling->kvHeadNum,
                                  ctx.tiling->softmaxScale, params.headDim, params.headDimAligned);
        PostTensor<deterministic>(ctx, ctx.dValue, ctx.dValueWorkspace, params.totalKvTokens * ctx.tiling->kvHeadNum,
                                  1.0f, params.valueDim, params.valueDimAligned);
    }

    __aicore__ inline void Gather(QsagContext<T, Tiling>& ctx, const TileTask& task)
    {
        const QsagParams& params = ctx.params;
        const uint32_t slot = task.id % SLOT_COUNT;
        const uint32_t indexSlot = params.groupRows <= 32 ? task.id % PIPELINE_STAGES : 0;
        // 上一轮同槽的 K/V 已由 Cube 消费完，才允许重新搬入。
        AscendC::WaitEvent(KV_FREE);
        GatherRows(ctx, params, task, slot, indexSlot);
        // 1:2 模式下同 cube 双 AIV 必须发同一 flag（AIC 端该 flag 需两侧都到达才置位）。
        CrossCoreSetFlag<2, PIPE_MTE3>(GATHER_READY);
    }

    // LSE/Di 行统计按 (token, head) owner 复用，覆盖该 owner 下的全部 tile。
    __aicore__ inline void EnsureRowStats(QsagContext<T, Tiling>& ctx, uint64_t token, uint64_t head)
    {
        if (rowStatsValid_ && rowStatsToken_ == token && rowStatsHead_ == head) {
            return;
        }
        CacheRowStats(ctx, token, head, ctx.params.groupRows);
        if constexpr (deterministic) {
            // Reuse idle Pre scratch. Extract lane zero of each FP32 block and broadcast
            // once per query, so all its tiles can subtract across rows with one repeat.
            auto mask = floatRowLocal1_.template ReinterpretCast<uint32_t>();
            Duplicate(mask, 0x01010101U, FLOATS_PER_BLOCK);
            const uint16_t repeats = (ctx.params.rowsPerAiv + FLOATS_PER_BLOCK - 1) / FLOATS_PER_BLOCK;
            uint64_t gathered = 0;
            for (uint32_t i = 0; i < SLOT_COUNT; ++i) {
                PipeBarrier<PIPE_V>();
                GatherMask(floatRowLocal0_, rowStatsLocal_[i], mask, false, 0, {1, repeats, 8, 0}, gathered);
                PipeBarrier<PIPE_V>();
                Brcb(rowStatsLocal_[i], floatRowLocal0_, repeats, BrcbRepeatParams(1, 8));
            }
            PipeBarrier<PIPE_V>();
        }
        rowStatsToken_ = token;
        rowStatsHead_ = head;
        rowStatsValid_ = true;
    }

    __aicore__ inline void ProcessProbability(QsagContext<T, Tiling>& ctx, const TileTask& task)
    {
        const QsagParams& params = ctx.params;
        const uint32_t slot = task.id % SLOT_COUNT;
        EnsureRowStats(ctx, task.token, task.head);
        AscendC::WaitEvent(SCORE_READY);
        // score_/grad_ are single-buffered: finish the previous tile's V reads before MTE2 overwrites them.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        const uint32_t kvWidth = deterministic ? task.KvWidth() : params.kvTileSize;
        // 每个 AIV 读回自己那半行（GM ND 行主序，rowsPerAiv*kvWidth 连续且 32B 对齐）。
        DataCopy(score_, ctx.scoreGm[slot][params.aivIndex * params.rowsPerAiv * kvWidth], params.rowsPerAiv * kvWidth);
        DataCopy(grad_, ctx.gradGm[slot][params.aivIndex * params.rowsPerAiv * kvWidth], params.rowsPerAiv * kvWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t firstRow = params.aivIndex * params.rowsPerAiv;
        const uint32_t validRows =
            firstRow < params.groupRows ? Min(params.rowsPerAiv, params.groupRows - firstRow) : 0;
        // Only actual head rows take part in the KV reduction. Rows in
        // [validRows, rowCapacityPerAiv) may hold Mmad output of padded Q/dO rows;
        // exp(0 - lse) would turn them into non-zero P and pollute MM4/MM5.
        if (validRows < params.rowCapacityPerAiv) {
            Duplicate(score_[validRows * kvWidth], 0.0f, (params.rowCapacityPerAiv - validRows) * kvWidth);
            Duplicate(grad_[validRows * kvWidth], 0.0f, (params.rowCapacityPerAiv - validRows) * kvWidth);
        }
        // A non-final first tile contains a full KV tile. One key on the first tile is one key for this query.
        if (deterministic && task.selected == 1 && task.first == 0 && validRows != 0) {
            CenterSingleKeyGradient(ctx, task, firstRow, validRows, kvWidth);
        }
        ProbabilityGradRows<deterministic>(score_, grad_, rowStatsLocal_[0], rowStatsLocal_[1], lseBroadcast_,
                                           diBroadcast_, ctx.tiling->softmaxScale, kvWidth, validRows, task.selected);
        // probabilityNd_/dsProbabilityNd_ also source the previous task's UB->GM copy
        // (MTE3). In the drain path two ProcessProbability calls are back-to-back, so
        // wait for that copy before overwriting the buffers.
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(probabilityNd_, score_, RoundMode::CAST_ROUND, params.rowsPerAiv * kvWidth);
        Cast(dsProbabilityNd_, grad_, RoundMode::CAST_ROUND, params.rowsPerAiv * kvWidth);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint32_t offset = params.aivIndex * params.rowsPerAiv * params.kvTileSize;
        StoreProbability(ctx, slot, offset, kvWidth);
        if (params.splitProbability) {
            // Preserve the part lost by the first cast. The Cube adds both products in FP32.
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            const uint32_t rowElements = params.rowsPerAiv * kvWidth;
            for (uint32_t start = 0; start < rowElements; start += VEC_ROW_SEGMENT) {
                WriteCastResidual(probabilityNd_[start], score_[start]);
                WriteCastResidual(dsProbabilityNd_[start], grad_[start]);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            StoreProbability(ctx, slot, params.groupCapacity * params.kvTileSize + offset, kvWidth);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(PROBABILITY_READY);
    }

    __aicore__ inline void Scatter(QsagContext<T, Tiling>& ctx, const TileTask& task)
    {
        const QsagParams& params = ctx.params;
        const uint32_t slot = task.id % SLOT_COUNT;
        const uint32_t indexSlot = params.groupRows <= 32 ? task.id % PIPELINE_STAGES : 0;
        // In deterministic mode each AIV owns one gradient, including all repeated indices.
        AscendC::WaitEvent(RESULT_READY);
        // 三槽索引：小 G 时 Gather 装入的索引仍在本 task 槽内，Scatter 免重载；
        // 大 G 单槽已被后续 Gather 覆盖，需重新加载。
        if (task.sparseRows != 0 && params.groupRows > 32) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            DataCopyExtParams indexParams{
                1, static_cast<uint32_t>(task.sparseRows / params.blockSize * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(indicesLocal_[0], ctx.filteredIndices[task.sparseBase + task.first], indexParams,
                        DataCopyPadExtParams<int32_t>{});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        constexpr uint32_t writersPerCube = deterministic ? 1 : AIV_PER_CUBE;
        const uint32_t rowsPerWriter = (deterministic ? task.KvWidth() : task.NzRows()) / writersPerCube;
        const uint32_t begin = deterministic ? 0 : params.aivIndex * rowsPerWriter;
        const uint32_t end = Min(task.selected, begin + rowsPerWriter);
        const bool writeValue = deterministic && params.aivIndex != 0;
        const uint32_t width = writeValue ? params.valueDimAligned : params.headDimAligned;
        auto& src = writeValue ? ctx.mm5[slot] : ctx.mm4[slot];
        auto& dst = writeValue ? ctx.dValueWorkspace : ctx.dKeyWorkspace;
        for (uint32_t row = begin; row < end;) {
            // A single gradient can use both contiguous staging areas.
            const uint32_t rows = Min((deterministic ? 2 : 1) * params.transferElements / width, end - row);
            DataCopy(gatherStaging0_, src[row * width], rows * width);
            if constexpr (!deterministic) {
                DataCopy(gatherStaging1_, ctx.mm5[slot][row * params.valueDimAligned], rows * params.valueDimAligned);
            }
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            SetAtomicAdd<float>();
            for (uint32_t copied = 0; copied < rows;) {
                const uint32_t position = row + copied;
                uint32_t run = rows - copied;
                const uint64_t token = ResolveRun(params, task, indexSlot, position, run);
                uint64_t offset = Offset(ctx.tiling, task.kbase + token, task.kvHead, false, width);
                if constexpr (deterministic) {
                    offset += params.writerIndex * params.totalKvTokens * ctx.tiling->kvHeadNum * width;
                }
                const uint64_t kvHeadGap = ctx.tiling->inputLayout == 1 ? 0 : ctx.tiling->kvHeadNum - 1;
                uint64_t dstGap = kvHeadGap * width * sizeof(float);
                uint64_t valueGap = kvHeadGap * params.valueDimAligned * sizeof(float);
                if (dstGap > MAX_FIXPIPE_STRIDE || valueGap > MAX_FIXPIPE_STRIDE) {
                    run = 1;
                    dstGap = 0;
                    valueGap = 0;
                }
                DataCopyExtParams copyParams{static_cast<uint16_t>(run), static_cast<uint32_t>(width * sizeof(float)),
                                             0, static_cast<uint32_t>(dstGap), 0};
                DataCopyPad(dst[offset], gatherStaging0_[copied * width], copyParams);
                if constexpr (!deterministic) {
                    const uint64_t valueOffset =
                        Offset(ctx.tiling, task.kbase + token, task.kvHead, false, params.valueDimAligned);
                    copyParams.blockLen = params.valueDimAligned * sizeof(float);
                    copyParams.dstStride = static_cast<uint32_t>(valueGap);
                    DataCopyPad(ctx.dValueWorkspace[valueOffset], gatherStaging1_[copied * params.valueDimAligned],
                                copyParams);
                }
                copied += run;
            }
            SetAtomicNone();
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            row += rows;
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(RESULT_FREE);
    }

public:
    // 按 causal 可见长度过滤一行稀疏索引：保留 [0, visible/Bs) 内的块号，
    // 压缩到 filteredIndices 的前缀并写回有效块数，供 AIC/AIV 主循环读取。
    __aicore__ inline void FilterQuery(QsagContext<T, Tiling>& ctx, uint64_t row, uint64_t visible, int32_t rawCount)
    {
        const QsagParams& params = ctx.params;
        const uint64_t complete = visible / params.blockSize;
        const uint32_t count =
            rawCount <= 0 ? 0 : static_cast<uint32_t>(Min(static_cast<uint64_t>(rawCount), ctx.tiling->topK));
        auto input = gatherStaging0_.template ReinterpretCast<int32_t>();
        auto output = input[params.transferElements];
        uint32_t kept = 0;
        const uint64_t base = row * ctx.tiling->topK;
        for (uint32_t first = 0; first < count; first += params.transferElements) {
            const uint32_t size = static_cast<uint32_t>(
                Min(static_cast<uint64_t>(params.transferElements), static_cast<uint64_t>(count - first)));
            DataCopyExtParams load{1, static_cast<uint32_t>(size * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(input, ctx.sparseBlockIdx[base + first], load, DataCopyPadExtParams<int32_t>{});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            uint32_t valid = 0;
            for (uint32_t i = 0; i < size; ++i) {
                const int32_t block = input.GetValue(i);
                if (block >= 0 && static_cast<uint64_t>(block) < complete) {
                    output.SetValue(valid++, block);
                }
            }
            if (valid != 0) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopyExtParams store{1, static_cast<uint32_t>(valid * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(ctx.filteredIndices[base + kept], output, store);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            kept += valid;
        }
        output.SetValue(0, static_cast<int32_t>(kept));
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyExtParams storeCount{1, sizeof(int32_t), 0, 0, 0};
        DataCopyPad(ctx.filteredCounts[row], output, storeCount);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

private:
    __aicore__ inline void StoreProbability(QsagContext<T, Tiling>& ctx, uint32_t slot, uint32_t offset,
                                            uint32_t kvWidth)
    {
        const QsagParams& params = ctx.params;
        if constexpr (deterministic) {
            // The aligned prefix is narrower than the GM row stride for partial tiles.
            DataCopyParams copy{static_cast<uint16_t>(params.rowsPerAiv), static_cast<uint16_t>(kvWidth / NZ_WIDTH), 0,
                                static_cast<uint16_t>((params.kvTileSize - kvWidth) / NZ_WIDTH)};
            DataCopy(ctx.probabilityGm[slot][offset], probabilityNd_, copy);
            DataCopy(ctx.dsProbabilityGm[slot][offset], dsProbabilityNd_, copy);
        } else {
            DataCopy(ctx.probabilityGm[slot][offset], probabilityNd_, params.rowsPerAiv * params.kvTileSize);
            DataCopy(ctx.dsProbabilityGm[slot][offset], dsProbabilityNd_, params.rowsPerAiv * params.kvTileSize);
        }
    }

    __aicore__ inline void WriteCastResidual(LocalTensor<T> rounded, LocalTensor<float> original)
    {
        // Row scratch is idle after row statistics and single-key centering. Deterministic
        // kernels do not allocate a separate LSE broadcast buffer.
        auto& scratch = deterministic ? floatRowLocal0_ : lseBroadcast_;
        Cast(scratch, rounded, RoundMode::CAST_NONE, VEC_ROW_SEGMENT);
        PipeBarrier<PIPE_V>();
        Sub(scratch, original, scratch, VEC_ROW_SEGMENT);
        PipeBarrier<PIPE_V>();
        Cast(rounded, scratch, RoundMode::CAST_ROUND, VEC_ROW_SEGMENT);
    }

    __aicore__ __attribute__((noinline)) void CenterSingleKeyGradient(QsagContext<T, Tiling>& ctx, const TileTask& task,
                                                                      uint32_t firstRow, uint32_t validRows,
                                                                      uint32_t kvWidth)
    {
        const QsagParams& params = ctx.params;
        const uint64_t key =
            task.sparseRows == 0 ?
                task.tailStart :
                static_cast<uint64_t>(ctx.filteredIndices.GetValue(task.sparseBase)) * params.blockSize;
        const uint64_t valueOffset =
            Offset(ctx.tiling, task.kbase + key, task.kvHead, false, params.valueInputRowPitch);
        ReadRow(inputRowLocal_, ctx.value, valueOffset, 1, params.valueDim, params.valueDimAligned);
        Cast(gatherStaging0_, inputRowLocal_, RoundMode::CAST_NONE, params.valueDimAligned);

        const uint64_t skipped =
            ctx.tiling->inputLayout == 1 ? (ctx.tiling->qSeqLen - 1) * params.valueDim * sizeof(T) : 0;
        const uint32_t rowsPerBatch = skipped > MAX_FIXPIPE_STRIDE ? 1 : TRANSFER_ROWS;
        const uint32_t rowBlocks = params.valueDimAligned / FLOATS_PER_BLOCK;
        BinaryRepeatParams broadcast{1, 1, 1, static_cast<uint8_t>(rowBlocks), 0, static_cast<uint8_t>(rowBlocks)};
        for (uint32_t row = 0; row < validRows; row += rowsPerBatch) {
            const uint32_t rows = Min(rowsPerBatch, validRows - row);
            const uint32_t stride = rows == 1 ? 0 : static_cast<uint32_t>(skipped);
            const uint64_t qOffset = Offset(ctx.tiling, task.token, task.head + firstRow + row, true, params.valueDim);
            ReadRow(inputRowLocal_, ctx.attentionOut, qOffset, rows, params.valueDim, params.valueDimAligned, stride);
            ReadRow(dOutRowLocal_, ctx.dOut, qOffset, rows, params.valueDim, params.valueDimAligned, stride);
            Cast(floatRowLocal0_, inputRowLocal_, RoundMode::CAST_NONE, rows * params.valueDimAligned);
            Cast(floatRowLocal1_, dOutRowLocal_, RoundMode::CAST_NONE, rows * params.valueDimAligned);
            PipeBarrier<PIPE_V>();
            // Compute dot(dOut, V - Out) directly so equal inputs cancel before the sum.
            for (uint32_t col = 0; col < params.valueDimAligned; col += VEC_ROW_SEGMENT) {
                Sub(floatRowLocal0_[col], gatherStaging0_[col], floatRowLocal0_[col],
                    Min(VEC_ROW_SEGMENT, params.valueDimAligned - col), rows, broadcast);
            }
            PipeBarrier<PIPE_V>();
            Mul(floatRowLocal0_, floatRowLocal0_, floatRowLocal1_, rows * params.valueDimAligned);
            PipeBarrier<PIPE_V>();
            ReduceDiRowsDeterministic(rows, params);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < rows; ++i) {
                grad_.SetValue((row + i) * kvWidth, diPerRowLocal_.GetValue(i * FLOATS_PER_BLOCK));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
        // This is the only tile for the query. Its gradient is already centered.
        Duplicate(rowStatsLocal_[1], 0.0f, validRows * FLOATS_PER_BLOCK);
        PipeBarrier<PIPE_V>();
    }

    // 每行 LSE/Di 放进独立的 32B 块（首元素有效，其余为 0）。
    __aicore__ inline void CacheRowStats(QsagContext<T, Tiling>& ctx, uint64_t token, uint64_t head, uint32_t rows)
    {
        const QsagParams& params = ctx.params;
        const uint32_t firstRow = params.aivIndex * params.rowsPerAiv;
        const uint32_t valid = firstRow < rows ? Min(params.rowsPerAiv, rows - firstRow) : 0;
        const uint64_t lseStride = LseHeadStride(ctx.tiling);
        const uint64_t diStride = ctx.tiling->inputLayout == 1 ? ctx.tiling->qSeqLen : 1;
        const uint64_t maxStrideElements = MAX_FIXPIPE_STRIDE / sizeof(float) + 1;
        if (lseStride > maxStrideElements || diStride > maxStrideElements / FLOATS_PER_BLOCK) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t row = 0; row < params.rowsPerAiv; ++row) {
                float lse = 0.0f;
                float di = 0.0f;
                if (row < valid) {
                    const uint64_t offset = Offset(ctx.tiling, token, head + firstRow + row, true, 1);
                    lse = ctx.lse.GetValue(LseOffset(ctx.tiling, token, head + firstRow + row));
                    di = ctx.di.GetValue(offset * FLOATS_PER_BLOCK);
                }
                rowStatsLocal_[0].SetValue(row * FLOATS_PER_BLOCK, lse);
                rowStatsLocal_[1].SetValue(row * FLOATS_PER_BLOCK, di);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            return;
        }
        if (valid < params.rowsPerAiv) {
            Duplicate(rowStatsLocal_[0][valid * FLOATS_PER_BLOCK], 0.0f,
                      (params.rowsPerAiv - valid) * FLOATS_PER_BLOCK);
            Duplicate(rowStatsLocal_[1][valid * FLOATS_PER_BLOCK], 0.0f,
                      (params.rowsPerAiv - valid) * FLOATS_PER_BLOCK);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        if (valid != 0) {
            const uint64_t offset = Offset(ctx.tiling, token, head + firstRow, true, 1);
            const uint64_t lseOffset = LseOffset(ctx.tiling, token, head + firstRow);
            DataCopyExtParams copyParams{static_cast<uint16_t>(valid), sizeof(float),
                                         static_cast<uint32_t>((lseStride - 1) * sizeof(float)), 0, 0};
            DataCopyPadExtParams<float> pad{true, 0, FLOATS_PER_BLOCK - 1, 0.0f};
            DataCopyPad(rowStatsLocal_[0], ctx.lse[lseOffset], copyParams, pad);
            copyParams.srcStride = static_cast<uint32_t>((diStride * FLOATS_PER_BLOCK - 1) * sizeof(float));
            DataCopyPad(rowStatsLocal_[1], ctx.di[offset * FLOATS_PER_BLOCK], copyParams, pad);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline uint64_t ResolveRun(const QsagParams& params, const TileTask& task, uint32_t indexSlot,
                                          uint32_t position, uint32_t& run)
    {
        if (position >= task.sparseRows) {
            return task.tailStart + (position - task.sparseRows);
        }
        const uint32_t offset = BlockOffset(params, position);
        run = Min(run, params.blockSize - offset);
        const uint64_t block = indicesLocal_[indexSlot].GetValue(BlockIndex(params, position));
        return block * params.blockSize + offset;
    }

    __aicore__ inline void GatherRows(QsagContext<T, Tiling>& ctx, const QsagParams& params, const TileTask& task,
                                      uint32_t slot, uint32_t indexSlot)
    {
        const uint32_t count = task.selected;
        if (task.sparseRows != 0) {
            const uint32_t entries = task.sparseRows / params.blockSize;
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            DataCopyExtParams indexParams{1, static_cast<uint32_t>(entries * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(indicesLocal_[indexSlot], ctx.filteredIndices[task.sparseBase + task.first], indexParams,
                        DataCopyPadExtParams<int32_t>{});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        // Each AIV owns half of the aligned KV rows. Coalesce rows inside each
        // sparse block; no copy crosses an index/block or ownership boundary.
        const uint32_t halfRows = (deterministic ? task.KvWidth() : task.NzRows()) / AIV_PER_CUBE;
        const uint32_t begin = params.aivIndex * halfRows;
        const uint32_t end = begin + halfRows;
        auto gatherKey = gatherStaging0_.template ReinterpretCast<T>();
        auto gatherValue = gatherStaging1_.template ReinterpretCast<T>();
        for (uint32_t row = begin; row < end;) {
            uint32_t rows = Min(params.transferElements / params.headDimAligned, end - row);
            if (row < count) {
                rows = Min(rows, count - row);
                for (uint32_t copied = 0; copied < rows;) {
                    const uint32_t position = row + copied;
                    uint32_t run = rows - copied;
                    const uint64_t token = ResolveRun(params, task, indexSlot, position, run);
                    const uint64_t tokenRows = ctx.tiling->inputLayout == 1 ? 1 : ctx.tiling->kvHeadNum;
                    uint64_t keyGap = (tokenRows * params.headDim - params.headDim) * sizeof(T);
                    uint64_t valueGap = (tokenRows * params.valueInputRowPitch - params.valueDim) * sizeof(T);
                    if (keyGap > MAX_FIXPIPE_STRIDE || valueGap > MAX_FIXPIPE_STRIDE) {
                        run = 1;
                        keyGap = 0;
                        valueGap = 0;
                    }
                    const uint64_t keyOffset =
                        Offset(ctx.tiling, task.kbase + token, task.kvHead, false, params.headDim);
                    const uint64_t valueOffset =
                        Offset(ctx.tiling, task.kbase + token, task.kvHead, false, params.valueInputRowPitch);
                    DataCopyExtParams copyParams{static_cast<uint16_t>(run),
                                                 static_cast<uint32_t>(params.headDim * sizeof(T)),
                                                 static_cast<uint32_t>(keyGap), 0, 0};
                    DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(params.headDimAligned - params.headDim),
                                                static_cast<T>(0)};
                    DataCopyPad(gatherKey[copied * params.headDimAligned], ctx.key[keyOffset], copyParams, pad);
                    copyParams.blockLen = params.valueDim * sizeof(T);
                    copyParams.srcStride = static_cast<uint32_t>(valueGap);
                    pad.rightPadding = static_cast<uint8_t>(params.valueDimAligned - params.valueDim);
                    DataCopyPad(gatherValue[copied * params.valueDimAligned], ctx.value[valueOffset], copyParams, pad);
                    copied += run;
                }
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            } else {
                Duplicate(gatherKey, static_cast<T>(0), rows * params.headDimAligned);
                Duplicate(gatherValue, static_cast<T>(0), rows * params.valueDimAligned);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            }
            DataCopy(ctx.selectedKey[slot][row * params.headDimAligned], gatherKey, rows * params.headDimAligned);
            DataCopy(ctx.selectedValue[slot][row * params.valueDimAligned], gatherValue, rows * params.valueDimAligned);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            row += rows;
        }
    }

    __aicore__ inline void ReadRow(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t offset, uint32_t rows,
                                   uint32_t width, uint32_t alignedWidth, uint32_t stride = 0)
    {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyExtParams copyParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(width * sizeof(T)), stride, 0,
                                     0};
        DataCopyPad(dst, src[offset], copyParams,
                    DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>(alignedWidth - width), static_cast<T>(0)});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    __aicore__ inline void ZeroWorkspace(GlobalTensor<float> gm, uint64_t count, const QsagParams& params)
    {
        const uint32_t zeroElements = Min(params.transferElements, 8192U);
        Duplicate(gatherStaging0_, 0.0f, zeroElements);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint64_t start = params.globalAivIndex * zeroElements; start < count;
             start += params.cubeCoreNum * AIV_PER_CUBE * zeroElements) {
            const uint32_t length = Min(zeroElements, count - start);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(float)), 0, 0, 0};
            DataCopyPad(gm[start], gatherStaging0_, copyParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    // di = sum(out .* dout)：PFA MsdRowSum 树归约范式（910B 2D repeat 的 repStride 为 32B block）。
    __aicore__ inline void ReduceDiRows(uint32_t rows, uint32_t alignedWidth)
    {
        uint32_t blockCount = alignedWidth / FLOATS_PER_BLOCK;
        const uint32_t remain = alignedWidth % FLOATS_PER_BLOCK;
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = alignedWidth / FLOATS_PER_BLOCK;
        repeatParams.src1RepStride = alignedWidth / FLOATS_PER_BLOCK;
        repeatParams.dstRepStride = alignedWidth / FLOATS_PER_BLOCK;
        // 尾块折入：非 8 的整数倍时把最后一段加到第 0 块。
        if (blockCount > 0 && remain > 0) {
            Add(floatRowLocal0_, floatRowLocal0_, floatRowLocal0_[blockCount * FLOATS_PER_BLOCK], remain, rows,
                repeatParams);
        }
        // 块对树归约，每轮两两相加，最终每行只剩首块。
        for (uint32_t loopCount = blockCount / 2; loopCount > 0; loopCount = blockCount / 2) {
            blockCount = (blockCount + 1) / 2;
            for (uint32_t block = 0; block < loopCount; ++block) {
                Add(floatRowLocal0_[block * FLOATS_PER_BLOCK], floatRowLocal0_[block * FLOATS_PER_BLOCK],
                    floatRowLocal0_[(block + blockCount) * FLOATS_PER_BLOCK], FLOATS_PER_BLOCK, rows, repeatParams);
            }
        }
        // dav_c220 的 dstRepStride 单位为元素、srcRepStride 单位为 32B 块：
        // 每行结果落到 diPerRowLocal_ 的第 r 个 32B 块。
        WholeReduceSum(diPerRowLocal_, floatRowLocal0_,
                       (alignedWidth < FLOATS_PER_BLOCK) ? alignedWidth : FLOATS_PER_BLOCK, rows, FLOATS_PER_BLOCK, 1,
                       alignedWidth / FLOATS_PER_BLOCK);
    }

    // Keep a full FP32 vector for the final sum. Folding to eight lanes first can amplify
    // rounding error when dP and Di nearly cancel. ReadRow zero-pads the aligned tail.
    __aicore__ inline void ReduceDiRowsDeterministic(uint32_t rows, const QsagParams& params)
    {
        const uint32_t rowStride = params.valueDimAligned / FLOATS_PER_BLOCK;
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = rowStride;
        repeatParams.src1RepStride = rowStride;
        repeatParams.dstRepStride = rowStride;
        for (uint32_t offset = VEC_ROW_SEGMENT; offset < params.valueDimAligned; offset += VEC_ROW_SEGMENT) {
            const uint32_t count = Min(VEC_ROW_SEGMENT, params.valueDimAligned - offset);
            Add(floatRowLocal0_, floatRowLocal0_, floatRowLocal0_[offset], count, rows, repeatParams);
            PipeBarrier<PIPE_V>();
        }
        // On arch22 the destination stride counts elements and the source stride counts 32-byte blocks.
        const uint32_t count = Min(VEC_ROW_SEGMENT, params.valueDimAligned);
        WholeReduceSum(diPerRowLocal_, floatRowLocal0_, count, rows, FLOATS_PER_BLOCK, 1, rowStride);
    }

    // AIC Fixpipe 只写 [0, 2*rowsPerAiv)；MM4/MM5 的 k 维覆盖 [2*rowsPerAiv, gcap)。
    // 若该区间含 L0C 垃圾（NaN/Inf），MM4/MM5 中 NaN x 0 = NaN 会毒化所有结果行，
    // 两个 AIV 在 Pre() 对四区 x 双槽的 padding 行幂等清零（disjoint 分片）。
    __aicore__ inline void ZeroGmPadding(QsagContext<T, Tiling>& ctx)
    {
        const QsagParams& params = ctx.params;
        const uint32_t firstPaddingRow = AIV_PER_CUBE * params.rowsPerAiv;
        const uint32_t paddingRowsPerAiv = (params.groupCapacity - firstPaddingRow) / AIV_PER_CUBE;
        if (paddingRowsPerAiv == 0) {
            return;
        }
        const uint32_t rowOffset = firstPaddingRow + params.aivIndex * paddingRowsPerAiv;
        const uint32_t paddingLength = paddingRowsPerAiv * params.kvTileSize;
        Duplicate(gatherStaging0_, 0.0f, paddingLength);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            DataCopy(ctx.scoreGm[slot][rowOffset * params.kvTileSize], gatherStaging0_, paddingLength);
            DataCopy(ctx.gradGm[slot][rowOffset * params.kvTileSize], gatherStaging0_, paddingLength);
        }
        auto zeroT = gatherStaging0_.template ReinterpretCast<T>();
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            DataCopy(ctx.probabilityGm[slot][rowOffset * params.kvTileSize], zeroT, paddingLength);
            DataCopy(ctx.dsProbabilityGm[slot][rowOffset * params.kvTileSize], zeroT, paddingLength);
            if (params.splitProbability) {
                const uint32_t residualOffset = (params.groupCapacity + rowOffset) * params.kvTileSize;
                DataCopy(ctx.probabilityGm[slot][residualOffset], zeroT, paddingLength);
                DataCopy(ctx.dsProbabilityGm[slot][residualOffset], zeroT, paddingLength);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void ReduceKv(QsagContext<T, Tiling>& ctx, GlobalTensor<float> source, uint64_t rows,
                                    uint64_t row, uint32_t count, uint32_t alignedWidth)
    {
        const QsagParams& params = ctx.params;
        const uint64_t writers = params.kvWriters;
        // Reserve one row group for the running sum. The two contiguous Gather buffers
        // hold at least 4096 floats, and the conversion buffer limits count to 1024.
        const uint64_t gap = (rows * alignedWidth - count) * sizeof(float);
        const uint32_t capacity = gap > UINT32_MAX ? 1 : 2 * params.transferElements / count - 1;
        for (uint64_t first = 0; first < writers; first += capacity) {
            // Keep writer zero as the accumulator when loading later batches.
            const uint32_t skip = first == 0 ? 0 : 1;
            const uint16_t batch = Min(capacity, writers - first);
            DataCopyExtParams load{batch, static_cast<uint32_t>(count * sizeof(float)),
                                   batch == 1 ? 0U : static_cast<uint32_t>(gap), 0, 0};
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyPad(gatherStaging0_[skip * count], source[(first * rows + row) * alignedWidth], load,
                        DataCopyPadExtParams<float>{});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t i = 1; i < batch + skip; ++i) {
                Add(gatherStaging0_, gatherStaging0_, gatherStaging0_[i * count], count);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    template <bool reduceKv = false>
    __aicore__ inline void PostTensor(QsagContext<T, Tiling>& ctx, GlobalTensor<T> output, GlobalTensor<float> source,
                                      uint64_t rows, float scale, uint32_t width, uint32_t alignedWidth)
    {
        const QsagParams& params = ctx.params;
        // Use the full conversion buffer for private KV reduction.
        const uint32_t rowsPerBatch = reduceKv ? TRANSFER_ROWS * MAX_HEAD_DIM / alignedWidth : TRANSFER_ROWS;
        for (uint64_t row = params.globalAivIndex * rowsPerBatch; row < rows;
             row += ctx.tiling->cubeCoreNum * AIV_PER_CUBE * rowsPerBatch) {
            const uint32_t batchRows = Min(rowsPerBatch, rows - row);
            auto& acc = reduceKv ? gatherStaging0_ : floatRowLocal0_;
            if constexpr (reduceKv) {
                ReduceKv(ctx, source, rows, row, batchRows * alignedWidth, alignedWidth);
            } else {
                DataCopy(acc, source[row * alignedWidth], batchRows * alignedWidth);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            Muls(acc, acc, scale, batchRows * alignedWidth);
            if constexpr (deterministic) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            Cast(inputRowLocal_, acc, RoundMode::CAST_ROUND, batchRows * alignedWidth);
            if constexpr (deterministic) {
                // The next load can reuse the FP32 buffer while MTE3 stores the converted rows.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams copyParams{static_cast<uint16_t>(batchRows), static_cast<uint32_t>(width * sizeof(T)), 0,
                                         0, 0};
            DataCopyPad(output[row * width], inputRowLocal_, copyParams);
            if constexpr (!deterministic) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    template <typename Element>
    __aicore__ inline LocalTensor<Element> TakeUb(uint32_t bytes, uint32_t& offset)
    {
        auto tensor = ubBuffer_.GetWithOffset<Element>(bytes / sizeof(Element), offset);
        offset += AlignBytes(bytes);
        return tensor;
    }

    TBuf<TPosition::VECCALC> ubBuffer_;
    LocalTensor<float> score_;
    LocalTensor<float> grad_;
    LocalTensor<float> rowStatsLocal_[SLOT_COUNT];
    LocalTensor<T> probabilityNd_;
    LocalTensor<T> dsProbabilityNd_;
    LocalTensor<int32_t> indicesLocal_[PIPELINE_STAGES];
    LocalTensor<T> inputRowLocal_;
    LocalTensor<T> dOutRowLocal_;
    LocalTensor<float> floatRowLocal0_;
    LocalTensor<float> floatRowLocal1_;
    LocalTensor<float> diPerRowLocal_;
    LocalTensor<float> gatherStaging0_;
    LocalTensor<float> gatherStaging1_;
    LocalTensor<float> lseBroadcast_;
    LocalTensor<float> diBroadcast_;
    bool rowStatsValid_ = false;
    uint64_t rowStatsToken_ = 0;
    uint64_t rowStatsHead_ = 0;
};

} // namespace QSAG
#endif // ATTENTION_QSAG_VECTOR_ENGINE_ARCH22_H
