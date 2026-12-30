/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_FULL_QUANT_UNION_H
#define GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_FULL_QUANT_UNION_H

#include "generic_block_sparse_attention_kernel_arch22_full_quant.h"
#include "../gbsa_sparse_pair_copy.hpp"

namespace GbsaKernelArch22::Int8 {

struct UnionTaskInfo {
    UnionRowAddress rows;
    uint64_t sparseRow;
    uint64_t sparseIdxBase;
    uint64_t exactMaskBase;
    uint64_t kvStorageStart;
    uint32_t kvLength;
    uint32_t batch;
    uint32_t kvHead;
    uint32_t taskRows;
};

template <class ElementO, bool outputLse, bool isPaged, uint32_t qLayout, uint32_t kvLayout>
class GbsaFullQuantUnionKernelArch22 {
    using Tiling = GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData;
    using Cube = GbsaFullQuantCubeArch22<false>;
    using Vector = GbsaFullQuantVectorArch22<ElementO, false, false, false>;
    using Source = SparseSource<isPaged, false, AscendC::GlobalTensor<int32_t>, true>;
    static constexpr uint16_t QK_READY = 1;
    static constexpr uint16_t P_READY = 2;
    static constexpr uint16_t PV_READY = 3;
    static constexpr uint16_t TASK_DONE = 4;
    static constexpr uint16_t L1_HANDOFF_EVENT = 7;

public:
    __aicore__ inline GbsaFullQuantUnionKernelArch22(const GbsaKernelParamsArch22& params, const Tiling& tiling)
        : tiling_(tiling),
          geometry_{static_cast<uint32_t>(tiling.blockShapeY),
                    GbsaSparsePairCopy::Log2PowerOfTwo(static_cast<uint32_t>(tiling.blockShapeY))},
          hasUsedQ_(params.sequsedQ != nullptr),
          hasUsedKv_(params.sequsedKv != nullptr)
    {
        constexpr bool tnd = qLayout == 0U;
        qStorage_.Init(params.cuSeqLengths, tnd ? 0U : tiling_.qSeqCapacity);
        if constexpr (!isPaged) {
            kvStorage_.Init(params.cuSeqLengthsKv, tnd ? 0U : tiling_.kvSeqCapacity);
        }
        if (hasUsedQ_) {
            usedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedQ));
        }
        if (isPaged || hasUsedKv_) {
            usedKv_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sequsedKv));
        }
    }

    __aicore__ inline void operator()(const GbsaKernelParamsArch22& params, const FullQuantScales& scales)
    {
        const auto* meta = reinterpret_cast<__gm__ const GbsaMetadata::Metadata*>(params.metaData);
        const uint32_t coreCount = AscendC::GetBlockNum();
        uint32_t flags = 0U;
        if (!GbsaFd::ValidateMetadata(meta, &tiling_, coreCount, &flags) ||
            flags != GbsaMetadata::FD_ACTUAL_BLOCK_PREFIX) {
            return;
        }
        const uint32_t taskCount = static_cast<uint32_t>(meta->saTotalTaskNum);
        uint32_t core = AscendC::GetBlockIdx();
#ifdef __DAV_C220_VEC__
        core /= AscendC::GetSubBlockNum();
#endif
        AscendC::GlobalTensor<int32_t> indices, counts, tables;
        indices.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockIdx));
        counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.sparseBlockCount));
        if constexpr (isPaged) {
            tables.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.blockTable));
        }

        // GM stage pitches use the host's max packed rows, even for a short final group.
        const uint32_t capacity = tiling_.baseTileInfo.qBaseTile;
        const uint32_t sElems = capacity * FullQuantLayout::KV_TILE;
        const uint32_t pElems = sElems;
        const uint32_t oElems = capacity * FullQuantLayout::HEAD_DIM;
        const uint64_t firstStage = static_cast<uint64_t>(core) * FullQuantLayout::STAGES;
        AscendC::GlobalTensor<int32_t> scores, temporary;
        AscendC::GlobalTensor<int8_t> probability;
        scores.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workSpace) + firstStage * sElems);
        probability.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.workSpace + tiling_.mm1OutSize) +
                                    firstStage * pElems);
        temporary.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(params.workSpace + tiling_.mm1OutSize + tiling_.smOnlineOutSize) +
            firstStage * oElems);

        constexpr bool headMajorKv = kvLayout == LAYOUT_BNSD || kvLayout == LAYOUT_PA_BNBD;
        const uint64_t kvTokenStride =
            headMajorKv ? tiling_.embeddingSize : static_cast<uint64_t>(tiling_.kvHeads) * tiling_.embeddingSize;
        const uint64_t kvHeadStride =
            headMajorKv ?
                static_cast<uint64_t>(isPaged ? tiling_.blockSize : tiling_.kvSeqCapacity) * tiling_.embeddingSize :
                tiling_.embeddingSize;
        NpuArch::Arch::Int8StaticResource resource;
#ifdef __DAV_C220_VEC__
        AscendC::GlobalTensor<float> qScale, kScale, vScale, pScale, lse;
        AscendC::GlobalTensor<uint32_t> mask;
        AscendC::GlobalTensor<ElementO> output;
        qScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.query));
        kScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.key));
        vScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.value));
        pScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales.probability));
        mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.attenMask));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ ElementO*>(params.o));
        if constexpr (outputLse) {
            lse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.softmaxLse));
        }
        Vector vector(resource);
        typename Vector::EpilogueOnlineSoftmax softmax{vector};
        typename Vector::EpilogueRescaleO rescale{vector};
        WritePadding(rescale, output, lse, core, coreCount);
        softmax.InitUnionTokenBits(tiling_.blockShapeX);
#else
        AscendC::GlobalTensor<int8_t> query, key, value;
        query.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.q));
        key.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.k));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.v));
        Cube cube(resource, tiling_.embeddingSize, tiling_.kvHeads, headMajorKv);
        typename Cube::BlockMmadQK qk{cube};
        typename Cube::BlockMmadPV pv{cube};
        cube.Init();
        bool taskDonePending = false;
        uint32_t pendingRowsRound = 0U;
#endif
        for (uint32_t taskId = core; taskId < taskCount; taskId += coreCount) {
            UnionTaskInfo task{};
            if (!DecodeTask(taskId, task)) {
                continue;
            }
            const int32_t count = counts.GetValue(task.sparseRow);
            auto taskIndices = indices[task.sparseIdxBase];
            const auto selection = ResolveUnionSelection(taskIndices, count, task.kvLength);
            const uint32_t selected = selection.blocks;
            if (selected == 0U) {
#ifdef __DAV_C220_VEC__
                // Wait until Cube has consumed the preceding TASK_DONE before signaling another one.
                AscendC::CrossCoreWaitFlag(QK_READY);
                WriteEmptyTask(rescale, output, lse, task);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(TASK_DONE);
#else
                // Empty tasks have no PV at which to consume the preceding completion.
                if (taskDonePending) {
                    AscendC::CrossCoreWaitFlag(TASK_DONE);
                }
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
                taskDonePending = true;
                pendingRowsRound = 0U;
#endif
                continue;
            }

            AscendC::GlobalTensor<int32_t> batchTable;
            if constexpr (isPaged) {
                batchTable = tables[static_cast<uint64_t>(task.batch) * tiling_.maxBlocksPerBatch];
            }
            Source source(taskIndices, batchTable, geometry_.blockY, task.kvLength, tiling_.maxBlocksPerBatch, selected,
                          tiling_.embeddingSize, kvTokenStride, kvHeadStride, false, geometry_.blockShift);
            const uint32_t rounds = geometry_.TileCount(selected);
            const uint32_t lead = rounds < FullQuantLayout::PRE_LAUNCH ? rounds : FullQuantLayout::PRE_LAUNCH;
#ifdef __DAV_C220_VEC__
            InitVector(vector, task, qScale, vScale, pScale);
            auto taskKScale = kScale;
            uint64_t scaleKvStart = task.kvStorageStart;
            uint64_t scaleKvTokens = tiling_.totalKvTokens;
            if constexpr (!isPaged && qLayout != 0U) {
                taskKScale = kScale[static_cast<uint64_t>(task.batch) * tiling_.kvHeads * tiling_.kvSeqCapacity];
                scaleKvStart = 0U;
                scaleKvTokens = tiling_.kvSeqCapacity;
            }
#else
            const uint32_t taskRowsRound = (task.taskRows + 15U) / 16U * 16U;
            if (taskDonePending && pendingRowsRound != 0U && pendingRowsRound != taskRowsRound) {
                // A different packed row pitch moves the L1 K/V/P boundaries.
                // Drain old L1 readers before any DMA writes to the new layout.
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1_HANDOFF_EVENT);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1_HANDOFF_EVENT);
            }
            LoadQuery(qk, query, task);
            Tile tiles[FullQuantLayout::STAGES];
            CompactVCopyPlan plans[FullQuantLayout::STAGES];
#endif

            // QK(t+3) follows PV(t), which requires P(t). PV(t+3) waits on
            // later P-ready events, after Vector has consumed OTmp(t).
            uint32_t cursor = 0U;
            for (uint32_t step = 0; step < rounds + lead; ++step) {
                if (step < rounds) {
                    const uint32_t stage = step % FullQuantLayout::STAGES;
#ifdef __DAV_C220_VEC__
                    Tile tile{};
                    if (vector.HasRows()) {
                        // All earlier sparse blocks are full and in caller order. Only the
                        // last block may be truncated, so every tile keeps its original column base.
                        const uint64_t maskColumn =
                            task.exactMaskBase + static_cast<uint64_t>(step) * FullQuantLayout::KV_TILE;
                        if (selection.contiguousTokens != 0U) {
                            tile = source.DescribeContiguousUnionTile(step, selection.startToken,
                                                                      selection.contiguousTokens);
                            softmax.template PrefetchContiguousUnionInputs<isPaged>(taskKScale, mask[maskColumn], tile,
                                                                                    tiling_.kScaleStride0, task.kvHead,
                                                                                    step, scaleKvStart, scaleKvTokens);
                        } else if (isPaged && geometry_.blockY <= 8U) {
                            if (geometry_.blockY == 8U) {
                                softmax.template PrefetchUnionPagedInputs<8U>(taskKScale, mask[maskColumn], source,
                                                                              cursor, selected, tiling_.kScaleStride0,
                                                                              task.kvHead, step, tile);
                            } else {
                                softmax.template PrefetchUnionPagedInputs<4U>(taskKScale, mask[maskColumn], source,
                                                                              cursor, selected, tiling_.kScaleStride0,
                                                                              task.kvHead, step, tile);
                            }
                        } else if (geometry_.blockY >= 8U) {
                            tile = softmax.template PrefetchUnionExactKScale<isPaged, true>(
                                taskKScale, source, cursor, selected, tiling_.kScaleStride0, task.kvHead, step,
                                scaleKvStart, scaleKvTokens);
                            softmax.PrefetchUnionMask(mask[maskColumn], tile);
                        } else {
                            tile = softmax.template PrefetchUnionExactKScale<isPaged, false>(
                                taskKScale, source, cursor, selected, tiling_.kScaleStride0, task.kvHead, step,
                                scaleKvStart, scaleKvTokens);
                            softmax.PrefetchUnionMask(mask[maskColumn], tile);
                        }
                        softmax.DecodeUnionMask(tile, tiling_.groupSize);
                        softmax.PrepareQScale(tiling_.scaleValue);
                    }
                    AscendC::CrossCoreWaitFlag(QK_READY);
                    softmax.template Softmax<true>(scores[stage * sElems], probability[stage * pElems], tile, step,
                                                   tiling_.scaleValue, tiling_.groupSize);
                    // Both AIVs signal, even when one owns no Q rows.
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_READY);
#else
                    tiles[stage] =
                        selection.contiguousTokens != 0U ?
                            source.DescribeContiguousUnionTile(step, selection.startToken, selection.contiguousTokens) :
                            source.DescribeTile(cursor, selected);
                    qk.template Qk<isPaged, true>(key, scores[stage * sElems], tiles[stage], tiling_.kStride0,
                                                  tiling_.vStride0, tiling_.kvHeads, task.kvHead, task.kvStorageStart,
                                                  source, plans[stage]);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
#endif
                }
                if (step >= lead) {
                    const uint32_t round = step - lead;
                    const uint32_t stage = round % FullQuantLayout::STAGES;
#ifdef __DAV_C220_VEC__
                    AscendC::CrossCoreWaitFlag(PV_READY);
                    rescale.template Update<true>(temporary[stage * oElems], round);
#else
                    pv.PrefetchV(value, tiles[stage], tiling_.kvHeads, plans[stage], 0U);
                    if (taskDonePending) {
                        // Q/K/QK can overlap the previous AIV tail. Drain it before PV reuses OTmp.
                        AscendC::CrossCoreWaitFlag(TASK_DONE);
                        taskDonePending = false;
                    }
                    AscendC::CrossCoreWaitFlag(P_READY);
                    pv.PrefetchP(probability[stage * pElems], stage, tiles[stage]);
                    pv.Pv(value, temporary[stage * oElems], tiles[stage], tiling_.kvHeads, stage, plans[stage]);
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_READY);
#endif
                }
            }
#ifdef __DAV_C220_VEC__
            StoreTask(rescale, output, lse, task);
            vector.Finish();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(TASK_DONE);
#else
            qk.ReleaseQuery();
            taskDonePending = true;
            pendingRowsRound = taskRowsRound;
#endif
        }
#ifndef __DAV_C220_VEC__
        if (taskDonePending) {
            AscendC::CrossCoreWaitFlag(TASK_DONE);
        }
        cube.Finish();
#endif
    }

    __aicore__ inline bool DecodeTask(uint32_t task, UnionTaskInfo& info) const
    {
        const uint32_t globalGroup = task / tiling_.kvHeads;
        if (globalGroup >= tiling_.qBlockNum) {
            return false;
        }
        const uint32_t unionSize = tiling_.blockShapeX;
        uint32_t group = globalGroup;
        for (uint32_t batch = 0U; batch < tiling_.batch; ++batch) {
            Sequence q{};
            if (!ReadSequence(qStorage_, usedQ_, hasUsedQ_, batch, q)) {
                return false;
            }
            const uint32_t groups = q.actual / unionSize + (q.actual % unionSize != 0U);
            if (group >= groups) {
                group -= groups;
                continue;
            }

            Sequence kv{};
            if constexpr (isPaged) {
                const int32_t length = usedKv_.GetValue(batch);
                if (length < 0) {
                    return false;
                }
                kv.actual = static_cast<uint32_t>(length);
            } else if (!ReadSequence(kvStorage_, usedKv_, hasUsedKv_, batch, kv)) {
                return false;
            }

            const uint32_t kvHead = task % tiling_.kvHeads;
            const uint32_t token = group * unionSize;
            const uint32_t remain = q.actual - token;
            const uint32_t tokens = remain < unionSize ? remain : unionSize;
            const uint64_t sparseRow = static_cast<uint64_t>(kvHead) * tiling_.qBlockNum + globalGroup;
            const uint64_t sparseIdxBase = sparseRow * tiling_.topK;
            info = {MakeRows(batch, q.start, token, kvHead),
                    sparseRow,
                    sparseIdxBase,
                    sparseIdxBase * geometry_.blockY,
                    kv.start,
                    kv.actual,
                    batch,
                    kvHead,
                    tokens * tiling_.groupSize};
            return true;
        }
        return false;
    }

    __aicore__ inline void LoadQuery(typename Cube::BlockMmadQK& qk, AscendC::GlobalTensor<int8_t> query,
                                     const UnionTaskInfo& task) const
    {
        qk.LoadUnionQuery(query, task.rows, task.taskRows, task.kvHead);
    }

    __aicore__ inline void InitVector(Vector& vector, const UnionTaskInfo& task, AscendC::GlobalTensor<float> qScale,
                                      AscendC::GlobalTensor<float> vScale, AscendC::GlobalTensor<float> pScale) const
    {
        const uint64_t vScaleOffset = static_cast<uint64_t>(task.kvHead) * tiling_.vScaleStride0;
        vector.InitUnion(task.taskRows, task.rows, qScale, vScale[vScaleOffset], pScale, tiling_.embeddingSize,
                         task.kvHead);
    }

    __aicore__ inline void StoreTask(typename Vector::EpilogueRescaleO& rescale, AscendC::GlobalTensor<ElementO> output,
                                     AscendC::GlobalTensor<float> lse, const UnionTaskInfo& task) const
    {
        rescale.template StoreUnion<outputLse>(output, lse, task.rows);
    }

    __aicore__ inline void WriteEmptyTask(typename Vector::EpilogueRescaleO& rescale,
                                          AscendC::GlobalTensor<ElementO> output, AscendC::GlobalTensor<float> lse,
                                          const UnionTaskInfo& task) const
    {
        rescale.template WriteEmptyOutput<outputLse, true>(output, lse, task.taskRows, tiling_.embeddingSize,
                                                           &task.rows);
    }

    __aicore__ inline void WritePadding(typename Vector::EpilogueRescaleO& rescale,
                                        AscendC::GlobalTensor<ElementO> output, AscendC::GlobalTensor<float> lse,
                                        uint32_t core, uint32_t coreCount) const
    {
        if (!hasUsedQ_) {
            return;
        }
        uint64_t paddingTask = 0U;
        for (uint32_t batch = 0U; batch < tiling_.batch; ++batch) {
            Sequence q{};
            if (!ReadSequence(qStorage_, usedQ_, true, batch, q)) {
                continue;
            }
            for (uint32_t token = q.actual; token < q.capacity; ++token) {
                for (uint32_t head = 0U; head < tiling_.kvHeads; ++head, ++paddingTask) {
                    if (paddingTask % coreCount == core) {
                        const auto rows = MakeRows(batch, q.start, token, head);
                        rescale.template WriteEmptyOutput<outputLse, true>(output, lse, tiling_.groupSize,
                                                                           tiling_.embeddingSize, &rows);
                    }
                }
            }
        }
    }

private:
    struct UnionSelection {
        uint32_t blocks;
        uint32_t startToken;
        uint32_t contiguousTokens; // Zero keeps the sparse path.
    };

    __aicore__ inline UnionSelection ResolveUnionSelection(AscendC::GlobalTensor<int32_t> indices, int32_t count,
                                                           uint32_t kvLength) const
    {
        if (count <= 0 || static_cast<uint32_t>(count) > tiling_.topK || kvLength == 0U) {
            return {};
        }
        uint64_t limit = kvLength;
        if constexpr (isPaged) {
            const uint64_t capacity = static_cast<uint64_t>(tiling_.maxBlocksPerBatch) * FullQuantLayout::PAGE_TOKENS;
            limit = limit < capacity ? limit : capacity;
        }
        uint32_t blocks = static_cast<uint32_t>(count);
        int32_t last = indices.GetValue(blocks - 1U);
        if (last < 0 || static_cast<uint64_t>(last) * geometry_.blockY >= limit) {
            // Clip the invalid suffix without changing the compact mask offsets.
            uint32_t first = 0U;
            uint32_t end = blocks - 1U;
            while (first < end) {
                const uint32_t mid = first + (end - first) / 2U;
                const int32_t id = indices.GetValue(mid);
                if (id >= 0 && static_cast<uint64_t>(id) * geometry_.blockY < limit) {
                    first = mid + 1U;
                } else {
                    end = mid;
                }
            }
            blocks = first;
            if (blocks == 0U) {
                return {};
            }
            last = indices.GetValue(blocks - 1U);
        }
        // Infer the only possible start from the last ID. Reject unaligned PA spans
        // before reading the first ID, since each chunk must stay within one page.
        if (static_cast<uint32_t>(last) < blocks - 1U) {
            return {blocks, 0U, 0U};
        }
        const uint32_t firstBlock = static_cast<uint32_t>(last) - (blocks - 1U);
        if constexpr (isPaged) {
            const uint32_t blocksPerPage = geometry_.Blocks(FullQuantLayout::PAGE_TOKENS);
            if ((firstBlock & (blocksPerPage - 1U)) != 0U) {
                return {blocks, 0U, 0U};
            }
        }
        // With strictly increasing IDs, matching endpoints prove there are no gaps.
        if (blocks > 1U && static_cast<uint32_t>(indices.GetValue(0U)) != firstBlock) {
            return {blocks, 0U, 0U};
        }
        const uint32_t startToken = firstBlock * geometry_.blockY;
        const uint64_t available = limit - startToken;
        const uint64_t tokens = static_cast<uint64_t>(blocks) * geometry_.blockY;
        return {blocks, startToken, static_cast<uint32_t>(tokens < available ? tokens : available)};
    }

    struct Sequence {
        uint64_t start;
        uint32_t actual;
        uint32_t capacity;
    };

    __aicore__ inline static bool ReadSequence(const StoragePrefix& storage, const AscendC::GlobalTensor<int32_t>& used,
                                               bool hasUsed, uint32_t batch, Sequence& seq)
    {
        const int64_t begin = storage.GetValue(batch);
        const int64_t end = storage.GetValue(batch + 1U);
        if (begin < 0 || end < begin || end - begin > UINT32_MAX) {
            return false;
        }
        const int64_t actual = hasUsed ? static_cast<int64_t>(used.GetValue(batch)) : end - begin;
        if (actual < 0 || actual > end - begin) {
            return false;
        }
        seq = {static_cast<uint64_t>(begin), static_cast<uint32_t>(actual), static_cast<uint32_t>(end - begin)};
        return true;
    }

    __aicore__ inline UnionRowAddress MakeRows(uint32_t batch, uint64_t start, uint32_t token, uint32_t head) const
    {
        return MakeUnionRowAddress(qLayout, tiling_.numHeads, tiling_.qSeqCapacity, tiling_.groupSize, batch, start,
                                   token, head);
    }

    const Tiling& tiling_;
    const UnionGeometry geometry_;
    StoragePrefix qStorage_, kvStorage_;
    AscendC::GlobalTensor<int32_t> usedQ_, usedKv_;
    bool hasUsedQ_, hasUsedKv_;
};

} // namespace GbsaKernelArch22::Int8
#endif // GENERIC_BLOCK_SPARSE_ATTENTION_KERNEL_ARCH22_FULL_QUANT_UNION_H
