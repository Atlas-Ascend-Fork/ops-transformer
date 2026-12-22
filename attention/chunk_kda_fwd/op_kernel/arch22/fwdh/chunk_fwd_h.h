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
#include "cube_tile.h"

namespace KdaFwdH::Arch22 {
using namespace AscendC;

// Each phase owns these counters until every matching wait has retired.
// IDs 11--13 (and A5 peer IDs 28--29) are reserved for the outer SyncAll.
struct FwdHSyncProtocol {
    static constexpr uint32_t H_READY = 6;
    static constexpr uint32_t P_READY = 0;
    static constexpr uint32_t V_READY = 4;
    static constexpr uint32_t D_READY = 2;
    static constexpr uint32_t UPDATE_DONE = 8;
    static constexpr uint32_t MODE = 0x2;
    template <pipe_t PIPE>
    __aicore__ static inline void CubeWait(uint32_t flag)
    {
        CrossCoreWaitFlag<MODE, PIPE>(flag);
    }
    template <pipe_t PIPE>
    __aicore__ static inline void CubeSet(uint32_t flag)
    {
        CrossCoreSetFlag<MODE, PIPE>(flag);
    }
};

struct SequenceSpan {
    uint32_t batch = 0;
    uint32_t begin = 0;
    uint32_t length = 0;
    uint32_t prefix = 0;
    uint32_t chunks = 0;
};

template <uint32_t C>
__aicore__ inline SequenceSpan ResolveSequence(const Args& args, uint32_t sequence)
{
    SequenceSpan span{};
    if (!args.tiling.isVarLen) {
        span.batch = sequence;
        span.length = args.tiling.seqLen;
        span.chunks = (span.length + C - 1) / C;
        return span;
    }
    GlobalTensor<int64_t> cu;
    cu.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(args.cuSeqlens));
    span.begin = static_cast<uint32_t>(cu.GetValue(sequence));
    span.length = static_cast<uint32_t>(cu.GetValue(sequence + 1) - span.begin);
    span.chunks = (span.length + C - 1) / C;
    for (uint32_t i = 0; i < sequence; ++i) {
        span.prefix += (static_cast<uint32_t>(cu.GetValue(i + 1) - cu.GetValue(i)) + C - 1) / C;
    }
    return span;
}

__aicore__ inline int64_t TokenOffset(const Args& args, const SequenceSpan& seq, uint32_t head, uint32_t token,
                                      uint32_t stride)
{
    return ((static_cast<int64_t>(seq.batch) * args.tiling.valueHeadNum + head) * args.tiling.seqLen + seq.begin +
            token) *
           stride;
}

__aicore__ inline int64_t StateOffset(const Args& args, const SequenceSpan& seq, uint32_t head, uint32_t chunk)
{
    constexpr int64_t kStateElements = static_cast<int64_t>(KdaForward::PAD_DIM) * KdaForward::PAD_DIM;
    const int64_t index = args.tiling.isVarLen ? static_cast<int64_t>(seq.prefix) + chunk : static_cast<int64_t>(chunk);
    return ((static_cast<int64_t>(seq.batch) * args.tiling.totalChunks + index) * args.tiling.valueHeadNum + head) *
           kStateElements;
}

template <typename T, uint32_t C>
class ChunkKdaFwdHVector {
    static constexpr uint32_t D = KdaForward::PAD_DIM;
    static constexpr uint32_t kFloatRowScratchCount = 4;
    using Tile = ChunkKdaFwdCubeTile<T>;

public:
    __aicore__ inline void Init(const Args& args, TPipe& pipe)
    {
        args_ = args;
        pipe.InitBuffer(stateBuf_, D * D * sizeof(float));
        pipe.InitBuffer(stateLowBuf_, D * D * sizeof(T));
        pipe.InitBuffer(productBuf_, D * D * sizeof(float));
        pipe.InitBuffer(floatRowsBuf_, kFloatRowScratchCount * D * sizeof(float));
        state_ = stateBuf_.Get<float>();
        stateLow_ = stateLowBuf_.Get<T>();
        product_ = productBuf_.Get<float>();
        row_ = floatRowsBuf_.Get<float>();
        gate_ = row_[D];
        temp_ = row_[D * 2];
    }

    // Stage (Vec, sync-free): Initialize resident FP32 state h_0 from initial_state (or zeros).
    __aicore__ inline void StageLoadInitialState(uint32_t sequence, uint32_t head)
    {
        Duplicate(state_, 0.0f, D * D);
        if (args_.initialState != nullptr) {
            Tile::template Sync<HardEvent::V_MTE2>();
            GlobalTensor<float> initial;
            initial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.initialState));
            const uint32_t kDim = args_.tiling.validKDim;
            const uint32_t vDim = args_.tiling.validVDim;
            const int64_t offset = (static_cast<int64_t>(sequence) * args_.tiling.valueHeadNum + head) * kDim * vDim;
            for (uint32_t row = 0; row < kDim; ++row) {
                DataCopy(state_[row * D], initial[offset + static_cast<int64_t>(row) * vDim], vDim);
            }
            Tile::template Sync<HardEvent::MTE2_V>();
        }
        // Duplicate is a Vector producer even when no initial-state DMA runs.
        // The following Cast must observe its first register block as well.
        PipeBarrier<PIPE_V>();
    }

    // Stage (Vec, sync-free): Quantize FP32 state snapshot h_hat_c = cast(h_c) -> hCompute (and optional hPublic).
    __aicore__ inline void StageSnapshotState(const SequenceSpan& seq, uint32_t head, uint32_t chunk)
    {
        Cast(stateLow_, state_, RoundMode::CAST_RINT, D * D);
        Tile::template Sync<HardEvent::V_MTE3>();
        GlobalTensor<T> h;
        h.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.hCompute));
        DataCopy(h[StateOffset(args_, seq, head, chunk)], stateLow_, D * D);
        if (args_.hPublic != nullptr) {
            const uint32_t kDim = args_.tiling.validKDim;
            const uint32_t vDim = args_.tiling.validVDim;
            const int64_t chunkIndex =
                args_.tiling.isVarLen ? static_cast<int64_t>(seq.prefix) + chunk : static_cast<int64_t>(chunk);
            const int64_t offset =
                ((static_cast<int64_t>(seq.batch) * args_.tiling.valueHeadNum + head) * args_.tiling.totalChunks +
                 chunkIndex) *
                kDim * vDim;
            h.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.hPublic));
            for (uint32_t row = 0; row < kDim; ++row) {
                DataCopy(h[offset + static_cast<int64_t>(row) * vDim], stateLow_[row * D], vDim);
            }
        }
        // stateLow_ is next reused by MTE2 to load U after the P-ready handshake.
        Tile::template Sync<HardEvent::MTE3_MTE2>();
    }

    // Stage (Vec, sync-free): Compute corrected value v_new^{(c)} = cast(u^{(c)} - P^{(c)}) -> vNew (and optional
    // vNewPublic).
    __aicore__ inline void StageComputeVNew(const SequenceSpan& seq, uint32_t head, uint32_t chunk, uint32_t rows,
                                            uint32_t core)
    {
        GlobalTensor<T> u;
        GlobalTensor<T> v;
        GlobalTensor<T> publicV;
        GlobalTensor<float> product;
        u.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.u));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.vNew));
        publicV.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(args_.vNewPublic));
        product.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.productWorkspace));
        const int64_t tokenOffset = TokenOffset(args_, seq, head, chunk * C, D);
        const uint32_t vDim = args_.tiling.validVDim;
        DataCopy(stateLow_, u[tokenOffset], rows * D);
        DataCopy(product_, product[static_cast<int64_t>(core) * C * D], rows * D);
        Tile::template Sync<HardEvent::MTE2_V>();
        for (uint32_t r = 0; r < rows; ++r) {
            Cast(temp_, stateLow_[r * D], RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Sub(temp_, temp_, product_[r * D], D);
            PipeBarrier<PIPE_V>();
            Cast(stateLow_[r * D], temp_, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_V>();
        }
        Tile::template Sync<HardEvent::V_MTE3>();
        DataCopy(v[tokenOffset], stateLow_, rows * D);
        if (args_.vNewPublic != nullptr) {
            for (uint32_t r = 0; r < rows; ++r) {
                DataCopy(publicV[TokenOffset(args_, seq, head, chunk * C + r, vDim)], stateLow_[r * D], vDim);
            }
        }
        Tile::template Sync<HardEvent::MTE3_MTE2>();
    }

    // Stage (Vec, sync-free): Recurrent FP32 state update h_{c+1} = exp(ln2 * G_{last,:}) * h_c + delta_h_c.
    __aicore__ inline void StageUpdateRecurrentState(const SequenceSpan& seq, uint32_t head, uint32_t chunk,
                                                     uint32_t rows, uint32_t core)
    {
        GlobalTensor<float> gk;
        GlobalTensor<float> update;
        gk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.gk));
        update.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.updateWorkspace));
        DataCopy(gate_, gk[TokenOffset(args_, seq, head, chunk * C + rows - 1, D)], D);
        DataCopy(product_, update[static_cast<int64_t>(core) * D * D], D * D);
        Tile::template Sync<HardEvent::MTE2_V>();
        Muls(gate_, gate_, KdaMath::kLn2, D);
        PipeBarrier<PIPE_V>();
        Exp(gate_, gate_, D);
        Tile::template Sync<HardEvent::V_S>();
        for (uint32_t r = 0; r < D; ++r) {
            Muls(state_[r * D], state_[r * D], gate_.GetValue(r), D);
        }
        // Scalar reads of gate_ must retire before the next chunk's MTE2 write.
        Tile::template Sync<HardEvent::S_MTE2>();
        PipeBarrier<PIPE_V>();
        Add(state_, state_, product_, D * D);
        // The next chunk's snapshot Cast consumes state_ on the Vector pipe.
        PipeBarrier<PIPE_V>();
        Tile::template Sync<HardEvent::V_MTE2>();
    }

    // Stage (Vec, sync-free): Export final FP32 recurrent state h_last -> finalState.
    __aicore__ inline void StageStoreFinalState(uint32_t sequence, uint32_t head)
    {
        if (args_.finalState == nullptr) {
            return;
        }
        const uint32_t kDim = args_.tiling.validKDim;
        const uint32_t vDim = args_.tiling.validVDim;
        const int64_t offset = (static_cast<int64_t>(sequence) * args_.tiling.valueHeadNum + head) * kDim * vDim;
        GlobalTensor<float> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.finalState));
        Tile::template Sync<HardEvent::V_MTE3>();
        for (uint32_t r = 0; r < kDim; ++r) {
            DataCopy(output[offset + static_cast<int64_t>(r) * vDim], state_[r * D], vDim);
        }
        Tile::template Sync<HardEvent::MTE3_V>();
    }

private:
    Args args_{};
    TBuf<TPosition::VECCALC> stateBuf_;
    TBuf<TPosition::VECCALC> stateLowBuf_;
    TBuf<TPosition::VECCALC> productBuf_;
    TBuf<TPosition::VECCALC> floatRowsBuf_;
    LocalTensor<float> state_;
    LocalTensor<float> product_;
    LocalTensor<float> row_;
    LocalTensor<float> gate_;
    LocalTensor<float> temp_;
    LocalTensor<T> stateLow_;
};

// Stage (Cube, sync-free): State projection P^{(c)} = W^{(c)} * h_hat_c -> productWorkspace.
template <typename T, uint32_t C>
__aicore__ inline void StageComputeStateProjection(ChunkKdaFwdCubeTile<T>& cube, const Args& args,
                                                   const SequenceSpan& seq, uint32_t head, uint32_t chunk,
                                                   uint32_t rows, uint32_t slot)
{
    constexpr uint32_t D = 128;
    const int64_t tokenOffset = TokenOffset(args, seq, head, chunk * C, D);
    cube.template ComputeProduct<false, false, true>(args.w, args.hCompute, tokenOffset,
                                                     StateOffset(args, seq, head, chunk), rows, D, D, D, D);
    cube.template Store<float>(args.productWorkspace, static_cast<int64_t>(slot) * C * D, rows, D, D);
}

// Stage (Cube, sync-free): State update increment delta_h_c = (kg^{(c)})^T * v_new^{(c)} -> updateWorkspace.
template <typename T, uint32_t C>
__aicore__ inline void StageComputeStateDelta(ChunkKdaFwdCubeTile<T>& cube, const Args& args, const SequenceSpan& seq,
                                              uint32_t head, uint32_t chunk, uint32_t rows, uint32_t slot)
{
    constexpr uint32_t D = 128;
    const int64_t tokenOffset = TokenOffset(args, seq, head, chunk * C, D);
    cube.template ComputeProduct<true, false, true>(args.kg, args.vNew, tokenOffset, tokenOffset, D, D, rows, D, D);
    cube.template Store<float>(args.updateWorkspace, static_cast<int64_t>(slot) * D * D, D, D, D);
}

template <typename T, uint32_t C>
__aicore__ inline void RunCube(const Args& args, TPipe& pipe, uint32_t core, uint64_t tasks)
{
    ChunkKdaFwdCubeTile<T> cube(pipe);
    for (uint64_t task = core; task < tasks; task += args.tiling.usedCoreNum) {
        const uint32_t head = task % args.tiling.valueHeadNum;
        const SequenceSpan seq = ResolveSequence<C>(args, task / args.tiling.valueHeadNum);
        for (uint32_t chunk = 0; chunk < seq.chunks; ++chunk) {
            const uint32_t remaining = seq.length - chunk * C;
            const uint32_t rows = remaining < C ? remaining : C;
            FwdHSyncProtocol::template CubeWait<PIPE_MTE2>(FwdHSyncProtocol::H_READY);
            StageComputeStateProjection<T, C>(cube, args, seq, head, chunk, rows, core);
            FwdHSyncProtocol::template CubeSet<PIPE_FIX>(FwdHSyncProtocol::P_READY);

            FwdHSyncProtocol::template CubeWait<PIPE_MTE2>(FwdHSyncProtocol::V_READY);
            StageComputeStateDelta<T, C>(cube, args, seq, head, chunk, rows, core);
            FwdHSyncProtocol::template CubeSet<PIPE_FIX>(FwdHSyncProtocol::D_READY);

            FwdHSyncProtocol::template CubeWait<PIPE_MTE2>(FwdHSyncProtocol::UPDATE_DONE);
        }
    }
}

template <typename T, uint32_t C>
__aicore__ inline void RunVector(const Args& args, TPipe& pipe, uint32_t core, uint64_t tasks)
{
    const bool owner = GetSubBlockIdx() == 0;
    ChunkKdaFwdHVector<T, C> vector;
    if (owner) {
        vector.Init(args, pipe);
    }
    for (uint64_t task = core; task < tasks; task += args.tiling.usedCoreNum) {
        const uint32_t sequence = task / args.tiling.valueHeadNum;
        const uint32_t head = task % args.tiling.valueHeadNum;
        const SequenceSpan seq = ResolveSequence<C>(args, sequence);
        if (owner) {
            vector.StageLoadInitialState(sequence, head);
        }
        for (uint32_t chunk = 0; chunk < seq.chunks; ++chunk) {
            const uint32_t remaining = seq.length - chunk * C;
            const uint32_t rows = remaining < C ? remaining : C;
            if (owner) {
                vector.StageSnapshotState(seq, head, chunk);
            }
            CrossCoreSetFlag<FwdHSyncProtocol::MODE, PIPE_MTE3>(FwdHSyncProtocol::H_READY);

            CrossCoreWaitFlag<FwdHSyncProtocol::MODE, PIPE_MTE2>(FwdHSyncProtocol::P_READY);
            if (owner) {
                vector.StageComputeVNew(seq, head, chunk, rows, core);
            }
            CrossCoreSetFlag<FwdHSyncProtocol::MODE, PIPE_MTE3>(FwdHSyncProtocol::V_READY);

            CrossCoreWaitFlag<FwdHSyncProtocol::MODE, PIPE_MTE2>(FwdHSyncProtocol::D_READY);
            if (owner) {
                vector.StageUpdateRecurrentState(seq, head, chunk, rows, core);
            }
            CrossCoreSetFlag<FwdHSyncProtocol::MODE, PIPE_V>(FwdHSyncProtocol::UPDATE_DONE);
        }
        if (owner) {
            vector.StageStoreFinalState(sequence, head);
        }
    }
}

template <typename T, uint32_t C>
__aicore__ inline void Run(const Args& args, TPipe& pipe)
{
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
    }
    const uint32_t sequences = args.tiling.isVarLen ? args.tiling.seqNum : args.tiling.batch;
    const uint64_t tasks = static_cast<uint64_t>(sequences) * args.tiling.valueHeadNum;
    if ASCEND_IS_AIC {
        RunCube<T, C>(args, pipe, core, tasks);
    }
    if ASCEND_IS_AIV {
        RunVector<T, C>(args, pipe, core, tasks);
    }
}
} // namespace KdaFwdH::Arch22
