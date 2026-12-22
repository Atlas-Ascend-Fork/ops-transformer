/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHUNK_KDA_FWD_PREPARE_UTILS_H
#define CHUNK_KDA_FWD_PREPARE_UTILS_H

#include "chunk_kda_fwd_prepare_policy.h"
#include "../../chunk_kda_fwd_struct.h"

namespace KdaPrepare {

__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return divisor == 0 ? 0 : value / divisor + (value % divisor != 0);
}

__aicore__ inline uint32_t WorkgroupId()
{
    if ASCEND_IS_AIV {
        const uint32_t subBlockNum = AscendC::GetSubBlockNum();
        return subBlockNum == 0 ? 0 : AscendC::GetBlockIdx() / subBlockNum;
    }
    return AscendC::GetBlockIdx();
}

__aicore__ inline bool ResolveChunk(const PrepareKernelArgs& args, uint32_t globalChunk, ChunkRange& chunk)
{
    chunk.globalChunk = globalChunk;
    if (!args.tiling.isVarLen) {
        const uint32_t chunksPerSequence = CeilDiv(args.tiling.seqLen, Shape::kChunkRows);
        if (chunksPerSequence == 0) {
            return false;
        }
        chunk.sequence = globalChunk / chunksPerSequence;
        chunk.batchIndex = chunk.sequence;
        const uint32_t chunkInSequence = globalChunk % chunksPerSequence;
        chunk.tokenBegin = chunkInSequence * Shape::kChunkRows;
        chunk.validRows = args.tiling.seqLen - chunk.tokenBegin;
        if (chunk.validRows > Shape::kChunkRows) {
            chunk.validRows = Shape::kChunkRows;
        }
        return chunk.sequence < args.tiling.batch && chunk.validRows != 0;
    }

    const KdaForward::VarLenChunkLoc loc = KdaForward::LocateVarLenChunk<Shape::kChunkRows>(
        args.cuSeqlens, args.chunkIndices, args.tiling.seqNum, args.tiling.seqLen, globalChunk);
    if (!loc.valid) {
        return false;
    }
    chunk.sequence = loc.seqId;
    chunk.batchIndex = 0;
    chunk.tokenBegin = loc.tokenBegin;
    chunk.validRows = loc.validRows;
    return true;
}

// Chunk-independent balanced dispatch in units of 4-head pipeline groups:
// 1. Distribute total (chunk x 4-head group) tasks evenly across all cores (max imbalance <= 1 group).
// 2. Keep every task aligned to Shape::kHeadsPerGroup (4) to saturate the 4-head pipeline.
// 3. Merge consecutive groups belonging to the same chunk into one ProcessChunkHeadRange call.
struct WorkgroupTaskRange {
    uint64_t nextTask = 0;
    uint64_t taskEnd = 0;
    uint32_t headGroupCount = 0;
};

__aicore__ inline WorkgroupTaskRange MakeWorkgroupTaskRange(const PrepareKernelArgs& args, uint32_t workgroup)
{
    WorkgroupTaskRange range{};
    const uint32_t coreCount = args.tiling.usedCoreNum;
    const uint32_t headGroupCount = CeilDiv(args.tiling.valueHeadNum, Shape::kHeadsPerGroup);
    if (coreCount == 0 || workgroup >= coreCount || headGroupCount == 0) {
        return range;
    }
    const uint64_t chunkWork = args.tiling.isVarLen ?
                                   static_cast<uint64_t>(args.tiling.totalChunks) :
                                   static_cast<uint64_t>(args.tiling.batch) * args.tiling.totalChunks;
    const uint64_t totalGroups = chunkWork * headGroupCount;
    range.nextTask = totalGroups * workgroup / coreCount;
    range.taskEnd = totalGroups * (workgroup + 1) / coreCount;
    range.headGroupCount = headGroupCount;
    return range;
}

__aicore__ inline bool NextWorkgroupChunkHeadRange(const PrepareKernelArgs& args, WorkgroupTaskRange& range,
                                                   ChunkRange& chunk, uint32_t& headBegin, uint32_t& headEnd)
{
    while (range.nextTask < range.taskEnd) {
        const uint32_t globalChunk = static_cast<uint32_t>(range.nextTask / range.headGroupCount);
        const uint32_t firstHeadGroup = static_cast<uint32_t>(range.nextTask % range.headGroupCount);
        uint64_t segmentEnd = static_cast<uint64_t>(globalChunk + 1) * range.headGroupCount;
        if (segmentEnd > range.taskEnd) {
            segmentEnd = range.taskEnd;
        }
        const uint32_t segmentGroups = static_cast<uint32_t>(segmentEnd - range.nextTask);
        range.nextTask = segmentEnd;
        headBegin = firstHeadGroup * Shape::kHeadsPerGroup;
        headEnd = (firstHeadGroup + segmentGroups) * Shape::kHeadsPerGroup;
        if (headEnd > args.tiling.valueHeadNum) {
            headEnd = args.tiling.valueHeadNum;
        }
        if (ResolveChunk(args, globalChunk, chunk)) {
            return true;
        }
    }
    return false;
}

__aicore__ inline uint32_t QkHeadForValueHead(const PrepareRuntimeTiling& tiling, uint32_t valueHead)
{
    if (tiling.qkHeadNum == 0 || tiling.valueHeadNum < tiling.qkHeadNum ||
        tiling.valueHeadNum % tiling.qkHeadNum != 0) {
        return 0;
    }
    const uint32_t headsPerQk = tiling.valueHeadNum / tiling.qkHeadNum;
    if (headsPerQk == 0) {
        return 0;
    }
    return valueHead / headsPerQk;
}

// QK 头组的第一个 HV 写公开输出，避免多个 AIV 重叠写同一段 GM。

__aicore__ inline int64_t QkInputOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk, uint32_t qkHead)
{
    if (tiling.inputSequenceMajor) {
        return ((static_cast<int64_t>(chunk.batchIndex) * tiling.seqLen + chunk.tokenBegin) * tiling.qkHeadNum +
                qkHead) *
               tiling.validKDim;
    }
    return ((static_cast<int64_t>(chunk.batchIndex) * tiling.qkHeadNum + qkHead) * tiling.seqLen + chunk.tokenBegin) *
           tiling.validKDim;
}

// 输入即使是 sequence-major，也只影响上面的 QkInputOffset。

__aicore__ inline int64_t ValueInputOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk,
                                           uint32_t valueHead)
{
    if (tiling.inputSequenceMajor) {
        return ((static_cast<int64_t>(chunk.batchIndex) * tiling.seqLen + chunk.tokenBegin) * tiling.valueHeadNum +
                valueHead) *
               tiling.validVDim;
    }
    return ((static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
            chunk.tokenBegin) *
           tiling.validVDim;
}

__aicore__ inline int64_t RawGateInputOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk,
                                             uint32_t valueHead)
{
    if (tiling.inputSequenceMajor) {
        return ((static_cast<int64_t>(chunk.batchIndex) * tiling.seqLen + chunk.tokenBegin) * tiling.valueHeadNum +
                valueHead) *
               tiling.validKDim;
    }
    return ((static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
            chunk.tokenBegin) *
           tiling.validKDim;
}

__aicore__ inline int64_t BetaInputOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk,
                                          uint32_t valueHead)
{
    return (static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
           chunk.tokenBegin;
}

__aicore__ inline int64_t HeadTensorOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk,
                                           uint32_t valueHead, uint32_t dimension)
{
    return ((static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
            chunk.tokenBegin) *
           dimension;
}

__aicore__ inline int64_t HeadScalarOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk,
                                           uint32_t valueHead)
{
    return (static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
           chunk.tokenBegin;
}

__aicore__ inline int64_t AOutputOffset(const PrepareRuntimeTiling& tiling, const ChunkRange& chunk, uint32_t valueHead)
{
    return ((static_cast<int64_t>(chunk.batchIndex) * tiling.valueHeadNum + valueHead) * tiling.seqLen +
            chunk.tokenBegin) *
           Shape::kChunkRows;
}

__aicore__ inline int64_t WorkspaceSlotBase(uint32_t workgroup, uint32_t slot, uint32_t workgroupStride)
{
    return static_cast<int64_t>(workgroup) * workgroupStride + static_cast<int64_t>(slot) * Workspace::kSlotStride;
}

__aicore__ inline int64_t WorkspaceSlotBase(uint32_t workgroup, uint32_t slot, uint32_t workgroupStride,
                                            uint32_t slotStride)
{
    return static_cast<int64_t>(workgroup) * workgroupStride + static_cast<int64_t>(slot) * slotStride;
}

} // namespace KdaPrepare

#endif // CHUNK_KDA_FWD_PREPARE_UTILS_H
