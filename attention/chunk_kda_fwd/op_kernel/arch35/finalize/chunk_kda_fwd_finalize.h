/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "../../chunk_kda_fwd_struct.h"
#include "../fwdh/cube_tile.h"

namespace KdaFinalize::Arch35 {
using namespace AscendC;

struct FinalizeChunkRange {
    uint32_t batch = 0;
    uint32_t token = 0;
    uint32_t chunkIndex = 0;
    uint32_t rows = 0;
};

template <uint32_t C>
__aicore__ inline FinalizeChunkRange ResolveChunk(const Args& args, uint32_t globalChunk)
{
    FinalizeChunkRange chunk{};
    if (!args.tiling.isVarLen) {
        chunk.batch = globalChunk / args.tiling.totalChunks;
        chunk.chunkIndex = globalChunk % args.tiling.totalChunks;
        chunk.token = chunk.chunkIndex * C;
        const uint32_t remaining = args.tiling.seqLen - chunk.token;
        chunk.rows = remaining < C ? remaining : C;
    } else {
        const KdaForward::VarLenChunkLoc loc = KdaForward::LocateVarLenChunk<C>(
            args.cuSeqlens, args.chunkIndices, args.tiling.seqNum, args.tiling.seqLen, globalChunk);
        chunk.chunkIndex = globalChunk;
        chunk.token = loc.tokenBegin;
        chunk.rows = loc.validRows;
    }
    return chunk;
}

// Stage (Cube, sync-free): Single-L0C fused output tile
//   O^{(c)}_tile = cast(qgScaled^{(c)}_tile * h_hat_c + Aqk^{(c)}_tile * v_new^{(c)}) -> attnOut
template <typename T, uint32_t C>
__aicore__ inline void StageComputeAttnOutTile(KdaFwdH::Arch35::ChunkKdaFwdCubeTile<T>& cube, const Args& args,
                                               const FinalizeChunkRange& chunk, uint32_t head, int64_t token,
                                               int64_t state, uint32_t row, uint32_t rows)
{
    constexpr uint32_t D = 128;
    cube.template ComputeProduct<false, false, true>(args.qgScaled, args.hCompute, (token + row) * D, state, rows, D, D,
                                                     D, D);
    cube.template ComputeProduct<false, false, false>(args.aqk, args.vNew, (token + row) * C, token * D, rows, D,
                                                      chunk.rows, C, D);
    const uint32_t validVDim = args.tiling.validVDim;
    const int64_t output =
        ((static_cast<int64_t>(chunk.batch) * args.tiling.seqLen + chunk.token + row) * args.tiling.valueHeadNum +
         head) *
        validVDim;
    cube.template Store<T>(args.attnOut, output, rows, validVDim, args.tiling.valueHeadNum * validVDim);
}

template <typename T, uint32_t C>
__aicore__ inline void Run(const Args& args, TPipe& pipe)
{
    // AIVs remain participants of the outer fused kernel's two phase barriers.
    // The direct GM-to-L1 path needs no AIV producer in this phase.
    if ASCEND_IS_AIC {
        constexpr uint32_t D = 128;
        constexpr uint32_t ROW_TILE = 64;
        const uint64_t chunks = args.tiling.isVarLen ?
                                    args.tiling.totalChunks :
                                    static_cast<uint64_t>(args.tiling.batch) * args.tiling.totalChunks;
        const uint64_t tasks = chunks * args.tiling.valueHeadNum;
        KdaFwdH::Arch35::ChunkKdaFwdCubeTile<T> cube(pipe);
        for (uint64_t task = GetBlockIdx(); task < tasks; task += args.tiling.usedCoreNum) {
            const uint32_t head = task % args.tiling.valueHeadNum;
            const FinalizeChunkRange chunk = ResolveChunk<C>(args, task / args.tiling.valueHeadNum);
            const int64_t token =
                (static_cast<int64_t>(chunk.batch) * args.tiling.valueHeadNum + head) * args.tiling.seqLen +
                chunk.token;
            const int64_t state = ((static_cast<int64_t>(chunk.batch) * args.tiling.totalChunks + chunk.chunkIndex) *
                                       args.tiling.valueHeadNum +
                                   head) *
                                  D * D;
            for (uint32_t row = 0; row < chunk.rows; row += ROW_TILE) {
                const uint32_t remaining = chunk.rows - row;
                const uint32_t rows = remaining < ROW_TILE ? remaining : ROW_TILE;
                StageComputeAttnOutTile<T, C>(cube, args, chunk, head, token, state, row, rows);
            }
        }
    }
    (void)pipe;
}
} // namespace KdaFinalize::Arch35
