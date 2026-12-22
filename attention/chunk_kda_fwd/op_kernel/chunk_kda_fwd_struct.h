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

#include <cstdint>
#include "kernel_operator.h"
#include "chunk_kda_fwd_tiling_key.h"

// Shared mathematical constants across A2/A5 Prepare and FwdH kernels.
namespace KdaMath {
constexpr float kLn2 = 0.69314718055994530942F;
constexpr float kRcpLn2 = 1.44269504088896340736F;
constexpr float kMaxFiniteFp32 = 3.402823466e38F;
constexpr float kScoreExpLowerBase2 = -126.0F;
constexpr float kScoreExpUpperBase2 = 120.0F;
constexpr float kGateScaleLowerBase2 = -80.0F;
constexpr float kGateScaleUpperBase2 = 80.0F;
} // namespace KdaMath

// Shared arguments and workspace offsets for the three computation stages.
namespace KdaForward {
struct KernelArgs {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR gate;
    GM_ADDR beta;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR initialState;
    GM_ADDR cuSeqlens;
    GM_ADDR chunkIndices;
    GM_ADDR attnOut;
    GM_ADDR finalState;
    GM_ADDR gk;
    GM_ADDR aqk;
    GM_ADDR akk;
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR workspace;
};

struct VarLenChunkLoc {
    uint32_t seqId = 0;
    uint32_t tokenBegin = 0;
    uint32_t validRows = 0;
    bool valid = false;
};

template <uint32_t ChunkSize>
__aicore__ inline VarLenChunkLoc LocateVarLenChunk(GM_ADDR cuSeqlensAddr, GM_ADDR chunkIndicesAddr, uint32_t seqNum,
                                                   uint32_t seqLen, uint64_t globalChunk)
{
    VarLenChunkLoc loc{};
    if (cuSeqlensAddr == nullptr || seqNum == 0) {
        return loc;
    }
    AscendC::GlobalTensor<int64_t> cuSeqlens;
    cuSeqlens.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cuSeqlensAddr));
    int64_t seqId = -1;
    int64_t chunkInSeq = -1;
    if (chunkIndicesAddr != nullptr) {
        AscendC::GlobalTensor<int64_t> chunkIndices;
        chunkIndices.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(chunkIndicesAddr));
        seqId = chunkIndices.GetValue(globalChunk * 2);
        chunkInSeq = chunkIndices.GetValue(globalChunk * 2 + 1);
    } else {
        uint64_t chunkOffset = 0;
        for (uint32_t seq = 0; seq < seqNum; ++seq) {
            const int64_t seqStart = cuSeqlens.GetValue(seq);
            const int64_t seqEnd = cuSeqlens.GetValue(seq + 1);
            if (seqStart < 0 || seqEnd < seqStart) {
                return loc;
            }
            const uint64_t seqChunks = (static_cast<uint64_t>(seqEnd - seqStart) + ChunkSize - 1) / ChunkSize;
            if (globalChunk < chunkOffset + seqChunks) {
                seqId = static_cast<int64_t>(seq);
                chunkInSeq = static_cast<int64_t>(globalChunk - chunkOffset);
                break;
            }
            chunkOffset += seqChunks;
        }
    }
    if (seqId < 0 || chunkInSeq < 0 || seqId >= static_cast<int64_t>(seqNum)) {
        return loc;
    }
    const int64_t seqStart = cuSeqlens.GetValue(seqId);
    const int64_t seqEnd = cuSeqlens.GetValue(seqId + 1);
    const int64_t tokenBegin = seqStart + chunkInSeq * static_cast<int64_t>(ChunkSize);
    if (seqStart < 0 || seqEnd < seqStart || tokenBegin >= seqEnd || tokenBegin >= static_cast<int64_t>(seqLen) ||
        seqEnd > static_cast<int64_t>(seqLen)) {
        return loc;
    }
    const uint64_t remaining = static_cast<uint64_t>(seqEnd - tokenBegin);
    loc.seqId = static_cast<uint32_t>(seqId);
    loc.tokenBegin = static_cast<uint32_t>(tokenBegin);
    loc.validRows = remaining < ChunkSize ? static_cast<uint32_t>(remaining) : ChunkSize;
    loc.valid = loc.validRows != 0;
    return loc;
}
} // namespace KdaForward

namespace KdaPrepare {
struct PrepareRuntimeTiling {
    uint32_t batch = 0;
    uint32_t seqNum = 0;
    uint32_t seqLen = 0;
    uint32_t qkHeadNum = 0;
    uint32_t valueHeadNum = 0;
    uint32_t totalChunks = 0;
    uint32_t usedCoreNum = 0;
    uint32_t validKDim = 128;
    uint32_t validVDim = 128;
    uint32_t ubSize = 0;
    uint32_t l1Size = 0;
    uint32_t l0ASize = 0;
    uint32_t l0BSize = 0;
    uint32_t l0CSize = 0;
    float lowerBound = -5.0F;
    float scale = 1.0F;
    bool useGateInKernel = false;
    bool safeGate = false;
    bool isVarLen = false;
    bool inputSequenceMajor = false;
    bool hasDtBias = false;
    bool hasALog = false;
};
struct ChunkRange {
    uint32_t batchIndex = 0;
    uint32_t sequence = 0;
    uint32_t globalChunk = 0;
    uint32_t tokenBegin = 0;
    uint32_t validRows = 0;
};
struct PrepareKernelArgs {
    GM_ADDR q = nullptr;
    GM_ADDR k = nullptr;
    GM_ADDR v = nullptr;
    GM_ADDR rawGate = nullptr;
    GM_ADDR beta = nullptr;
    GM_ADDR aLog = nullptr;
    GM_ADDR dtBias = nullptr;
    GM_ADDR cuSeqlens = nullptr;
    GM_ADDR chunkIndices = nullptr;
    // The integration layer owns optional public output export. These are private padded128 buffers.
    GM_ADDR gk = nullptr;
    GM_ADDR w = nullptr;
    GM_ADDR u = nullptr;
    GM_ADDR qg = nullptr;
    GM_ADDR kg = nullptr;
    GM_ADDR qgScaled = nullptr;
    // Mandatory public matrices have the public C row stride; no head-dimension padding applies.
    GM_ADDR aqk = nullptr;
    GM_ADDR akk = nullptr;
    GM_ADDR workspace = nullptr;
    PrepareRuntimeTiling tiling{};
};
} // namespace KdaPrepare

// Merge into chunk_kda_fwd_struct.h. All intermediates use PAD_DIM=128.
namespace KdaFwdH {
struct RuntimeTiling {
    uint32_t batch;
    uint32_t seqNum;
    uint32_t seqLen;
    uint32_t valueHeadNum;
    uint32_t totalChunks; // dense: per sequence; varlen: packed total
    uint32_t usedCoreNum;
    uint32_t validKDim;
    uint32_t validVDim;
    bool isVarLen;
};
struct Args {
    GM_ADDR w;
    GM_ADDR u;
    GM_ADDR kg;
    GM_ADDR gk;
    GM_ADDR initialState; // optional, FP32, canonical KV, actual K x V
    GM_ADDR cuSeqlens;
    GM_ADDR hCompute;         // T, [batch, chunks, heads, 128, 128]
    GM_ADDR hPublic;          // optional T, L0 head-first [batch, heads, chunks, K, V]
    GM_ADDR vNew;             // T, [batch, heads, seqLen, 128]
    GM_ADDR vNewPublic;       // optional T, [batch, heads, seqLen, V]
    GM_ADDR finalState;       // optional FP32, canonical KV, actual K x V
    GM_ADDR productWorkspace; // FP32, [slots, chunkSize, 128]; arch22: core, arch35: core * 2 + lane
    GM_ADDR updateWorkspace;  // FP32, [slots, 128, 128]; one slot per group on arch22, two on arch35
    RuntimeTiling tiling;
};
} // namespace KdaFwdH
namespace KdaFinalize {
struct RuntimeTiling {
    uint32_t batch;
    uint32_t seqNum;
    uint32_t seqLen;
    uint32_t valueHeadNum;
    uint32_t totalChunks;
    uint32_t usedCoreNum;
    uint32_t validVDim;
    bool isVarLen;
};
struct Args {
    GM_ADDR qgScaled; // T, [batch, heads, seqLen, 128]
    GM_ADDR aqk;      // T, [batch, heads, seqLen, chunkSize]
    GM_ADDR vNew;     // T, [batch, heads, seqLen, 128]
    GM_ADDR hCompute; // T, [batch, chunks, heads, 128, 128]
    GM_ADDR cuSeqlens;
    GM_ADDR chunkIndices;
    GM_ADDR attnOut; // T, sequence major, actual V
    RuntimeTiling tiling;
};
} // namespace KdaFinalize
