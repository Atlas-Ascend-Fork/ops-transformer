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

// The A2/A3 mixed-kernel wrapper uses the runtime workspace initializer.
#include "lib/matmul_intf.h"
#include "../chunk_kda_fwd_struct.h"
#include "prepare/chunk_kda_fwd_prepare.h"
#include "fwdh/chunk_fwd_h.h"
#include "finalize/chunk_kda_fwd_finalize.h"

namespace KdaForward::Arch22 {
using namespace AscendC;

__aicore__ inline void PhaseBarrier()
{
    // The previous phase's TPipe is already destroyed. SyncAll includes a
    // PIPE_ALL and needs no TPipe, so it also retires local pipes before the
    // next phase creates its resources. All physical MIX groups participate.
    SyncAll<false>();
}

template <typename T>
__aicore__ inline void ExportRows(GM_ADDR source, GM_ADDR destination, int64_t rows, uint32_t validDim,
                                  uint32_t usedCores, TPipe& pipe)
{
    if ASCEND_IS_AIV {
        if (destination == nullptr) {
            return;
        }
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, PAD_DIM * sizeof(T));
        auto local = buffer.Get<T>();
        GlobalTensor<T> input;
        GlobalTensor<T> output;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination));
        const auto readReady = pipe.AllocEventID<HardEvent::MTE2_MTE3>();
        const auto reusable = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        const auto vectorReusable = pipe.AllocEventID<HardEvent::MTE3_V>();
        const int64_t step = static_cast<int64_t>(usedCores) * GetSubBlockNum();
        for (int64_t row = static_cast<int64_t>(GetBlockIdx()); row < rows; row += step) {
            // D is a multiple of 16: every row is a complete 32-byte DMA block.
            DataCopy(local, input[row * static_cast<int64_t>(PAD_DIM)], validDim);
            SetFlag<HardEvent::MTE2_MTE3>(readReady);
            WaitFlag<HardEvent::MTE2_MTE3>(readReady);
            DataCopy(output[row * static_cast<int64_t>(validDim)], local, validDim);
            SetFlag<HardEvent::MTE3_MTE2>(reusable);
            WaitFlag<HardEvent::MTE3_MTE2>(reusable);
        }
        // The next phase reuses UB address zero on V. The row-loop handshake
        // only delays MTE2, so it cannot protect that V writer from this DMA.
        SetFlag<HardEvent::MTE3_V>(vectorReusable);
        WaitFlag<HardEvent::MTE3_V>(vectorReusable);
        pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(readReady);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(reusable);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(vectorReusable);
        pipe.Reset();
    }
}

template <typename T, typename GateT, typename BetaT, uint32_t C, typename Tiling>
__aicore__ inline void Run(const KernelArgs& args, const Tiling& tiling)
{
    KdaPrepare::PrepareKernelArgs prepare{};
    prepare.q = args.q;
    prepare.k = args.k;
    prepare.v = args.v;
    prepare.rawGate = args.gate;
    prepare.beta = args.beta;
    prepare.aLog = tiling.hasALog ? args.aLog : nullptr;
    prepare.dtBias = tiling.hasDtBias ? args.dtBias : nullptr;
    prepare.cuSeqlens = tiling.isVarLen ? args.cuSeqlens : nullptr;
    prepare.chunkIndices = args.chunkIndices;
    prepare.gk = args.workspace + tiling.gkStorageOffset;
    prepare.w = args.workspace + tiling.wStorageOffset;
    prepare.u = args.workspace + tiling.uStorageOffset;
    prepare.qg = args.workspace + tiling.qgStorageOffset;
    prepare.kg = args.workspace + tiling.kgStorageOffset;
    prepare.qgScaled = args.workspace + tiling.qgScaledOffset;
    prepare.aqk = args.aqk;
    prepare.akk = args.akk;
    prepare.workspace = args.workspace + tiling.prepareScratchOffset;
    auto& p = prepare.tiling;
    p.batch = tiling.batch;
    p.seqNum = tiling.seqNum;
    p.seqLen = tiling.seqlen;
    p.qkHeadNum = tiling.qHeadNum;
    p.valueHeadNum = tiling.vHeadNum;
    p.totalChunks = tiling.totalChunks;
    p.usedCoreNum = tiling.usedCoreNum;
    p.validKDim = tiling.validKDim;
    p.validVDim = tiling.validVDim;
    p.ubSize = tiling.ubSize;
    p.l1Size = tiling.l1Size;
    p.l0ASize = tiling.l0ASize;
    p.l0BSize = tiling.l0BSize;
    p.l0CSize = tiling.l0CSize;
    p.lowerBound = tiling.lowerBound;
    p.scale = tiling.scale;
    p.isVarLen = tiling.isVarLen;
    p.inputSequenceMajor = tiling.inputSequenceMajor;
    p.hasDtBias = tiling.hasDtBias;
    p.hasALog = tiling.hasALog;
    p.useGateInKernel = tiling.useGateInKernel;
    p.safeGate = tiling.safeGate;
    // Reset clears event ownership without consuming SDK-reserved flags.
    // Use complete, non-overlapping TPipe lifetimes between compute phases.
    {
        TPipe pipe;
        KdaPrepare::Arch22::RunPrepare<T, GateT, BetaT, C>(prepare, pipe);
    }
    PhaseBarrier();

    KdaFwdH::Args state{};
    state.w = prepare.w;
    state.u = prepare.u;
    state.kg = prepare.kg;
    state.gk = prepare.gk;
    state.initialState = tiling.hasInitialState ? args.initialState : nullptr;
    state.cuSeqlens = prepare.cuSeqlens;
    state.hCompute = args.workspace + tiling.hStorageOffset;
    state.hPublic = tiling.storeH ? args.h : nullptr;
    state.vNew = args.workspace + tiling.vNewStorageOffset;
    state.vNewPublic = tiling.storeVNew ? args.vNew : nullptr;
    state.finalState = tiling.storeFinalState ? args.finalState : nullptr;
    state.productWorkspace = args.workspace + tiling.fwdHProductOffset;
    state.updateWorkspace = args.workspace + tiling.fwdHUpdateOffset;
    state.tiling = {tiling.batch,       tiling.seqNum,    tiling.seqlen,    tiling.vHeadNum, tiling.totalChunks,
                    tiling.usedCoreNum, tiling.validKDim, tiling.validVDim, tiling.isVarLen};
    {
        TPipe pipe;
        // The first barrier made every chunk visible. Exporters and FwdH only read
        // Prepare's private buffers, so exports need no additional global barrier.
        const int64_t rows = static_cast<int64_t>(tiling.batch) * tiling.vHeadNum * tiling.seqlen;
        ExportRows<float>(prepare.gk, tiling.storeGk ? args.gk : nullptr, rows, tiling.validKDim, tiling.usedCoreNum,
                          pipe);
        ExportRows<T>(prepare.w, tiling.storeW ? args.w : nullptr, rows, tiling.validKDim, tiling.usedCoreNum, pipe);
        ExportRows<T>(prepare.u, tiling.storeU ? args.u : nullptr, rows, tiling.validVDim, tiling.usedCoreNum, pipe);
        ExportRows<T>(prepare.qg, tiling.storeQG ? args.qg : nullptr, rows, tiling.validKDim, tiling.usedCoreNum, pipe);
        ExportRows<T>(prepare.kg, tiling.storeKg ? args.kg : nullptr, rows, tiling.validKDim, tiling.usedCoreNum, pipe);
        KdaFwdH::Arch22::Run<T, C>(state, pipe);
    }
    PhaseBarrier();

    KdaFinalize::Args output{};
    output.qgScaled = prepare.qgScaled;
    output.aqk = args.aqk;
    output.vNew = state.vNew;
    output.hCompute = state.hCompute;
    output.cuSeqlens = prepare.cuSeqlens;
    output.chunkIndices = args.chunkIndices;
    output.attnOut = args.attnOut;
    output.tiling = {tiling.batch,       tiling.seqNum,      tiling.seqlen,    tiling.vHeadNum,
                     tiling.totalChunks, tiling.usedCoreNum, tiling.validVDim, tiling.isVarLen};
    {
        TPipe pipe;
        KdaFinalize::Arch22::Run<T, C>(output, pipe);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace KdaForward::Arch22
