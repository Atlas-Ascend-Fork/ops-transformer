/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * AllReduce -> MhcPost -> complete HcPre_v2 -> RMSNorm, all-reduce mHC.
 *
 * Each communication AIV owns one peer Channel and submits one ordinary
 * WriteWithNotifyNbi request. Host assigns one peer to each endpoint group.
 * The calculation
 * AIVs reduce their local receive slots while communication AIVs issue these
 * requests. A single mode-0 AIV-wide barrier orders accumulator writes before
 * PostProject reads; per-channel Drain and BF16 conversion follow it.
 */
#include <cstdint>

#include "kernel_operator.h"
#include "adv_api/hcomm/hcomm.h"
#include "c_api/scalar_compute/scalar_compute.h"
#include "c_api/vector_datamove/vector_datamove.h"
#include "c_api/sync/sync.h"
#include "c_api/asc_simd.h"
#include "c_api/sys_var/sys_var.h"

#include "all_reduce_mhc_norm_def.h"
#include "mhc_post_project.h"
#include "mhc_finish.h"

namespace AllReduceMhcNorm {
using namespace AscendC;

__aicore__ inline uint64_t LoadPhase(uint64_t phaseStateAddr)
{
    return asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(phaseStateAddr));
}

__aicore__ inline void StorePhase(uint64_t phaseStateAddr, uint64_t phase)
{
    asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(phaseStateAddr), phase);
}

constexpr uint32_t kAlignBytes = FUSED_SEGMENT_BYTES;
constexpr uint32_t kElemsPerSegment = kAlignBytes / sizeof(uint16_t);
constexpr uint16_t kVfLanes = static_cast<uint16_t>(256U / sizeof(float));
// Modes 0/1/2 share each core's flag counters. Keep the AR barrier separate
// from MixedBarrier's flag 8: its Scalar wait can run ahead of this MTE2 wait.
constexpr int64_t INTER_FLAG_REDUCE_DONE = 10;

__aicore__ inline void CalcSegRange(uint32_t calcId, uint32_t calcAivNum, uint32_t totalSegments, uint32_t& segStart,
                                    uint32_t& segEnd)
{
    const uint32_t base = totalSegments / calcAivNum;
    const uint32_t extra = totalSegments % calcAivNum;
    segStart = calcId * base + (calcId < extra ? calcId : extra);
    segEnd = segStart + base + (calcId < extra ? 1U : 0U);
}

__aicore__ inline uint32_t PeerOfIndex(uint32_t index, uint32_t rankId)
{
    return index < rankId ? index : index + 1U;
}

template <typename T>
__simd_vf__ inline void InitAccVF(__ubuf__ T* src, __ubuf__ float* acc, uint16_t repeatTimes)
{
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t srcReg;
    vector_float value;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        asc_loadalign_unpack(srcReg, src + i * kVfLanes);
        asc_bfloat162float(value, srcReg, mask, ASC_POSITION_EVEN);
        asc_storealign(acc + i * kVfLanes, value, mask);
    }
}

template <typename T>
__simd_vf__ inline void ReduceAddOneVF(__ubuf__ T* src, __ubuf__ float* acc, uint16_t repeatTimes)
{
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t srcReg;
    vector_float value;
    vector_float sum;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        asc_loadalign_unpack(srcReg, src + i * kVfLanes);
        asc_bfloat162float(value, srcReg, mask, ASC_POSITION_EVEN);
        asc_loadalign(sum, acc + i * kVfLanes);
        asc_add(sum, value, sum, mask);
        asc_storealign(acc + i * kVfLanes, sum, mask);
    }
}

__simd_vf__ inline void ConvertAccToBf16VF(__ubuf__ float* acc, __ubuf__ bfloat16_t* output, uint16_t repeatTimes)
{
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    vector_float value;
    vector_bfloat16_t packed;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        asc_loadalign(value, acc + i * kVfLanes);
        asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(output) + i * kVfLanes / 2U, (vector_uint32_t)packed,
                            mask);
    }
}

__aicore__ inline void CommCoreRun(uint32_t peer, uint32_t rankId, uint64_t baseTag, uint32_t payloadBytes,
                                   uint64_t localDataAddr, uint64_t remoteDataBase, AscendC::ChannelHandle channel,
                                   AscendC::Hcomm<AscendC::COMM_PROTOCOL_UB_CTP>& hcomm)
{
    constexpr uint64_t slotBytes = static_cast<uint64_t>(DATA_BYTES);
    const uint64_t notifyValue = NOTIFY_READY_BASE + baseTag;
    const uint64_t phase = baseTag & 1U;
    const uint64_t dstData = remoteDataBase + (phase * MAX_RANKS + rankId) * slotBytes;
    const uint64_t dstNotify = remoteDataBase + NOTIFY_BASE_OFFSET + (phase * MAX_RANKS + rankId) * NOTIFY_SLOT_BYTES;
    hcomm.WriteWithNotifyNbi(channel, reinterpret_cast<GM_ADDR>(dstData), reinterpret_cast<GM_ADDR>(localDataAddr),
                             payloadBytes, reinterpret_cast<GM_ADDR>(dstNotify), notifyValue);
}

struct CommState26 {
    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UB_CTP> hcomm;
    AscendC::ChannelHandle channel{0U};
};

// Direct ChannelHandle lifecycle.  The scratch is retained until CommDrain
// because Hcomm::Drain uses the CQE view initialized by Hcomm::Init.
__aicore__ inline void CommSubmit(CommState26& state, const __ubuf__ CommContext* commContext, uint32_t commIdx,
                                  uint32_t rankId, uint64_t baseTag, uint32_t payloadBytes, uint64_t localDataAddr,
                                  __ubuf__ uint8_t* hcommWorkspace)
{
    const uint32_t peer = PeerOfIndex(commIdx, rankId);
    state.channel = static_cast<AscendC::ChannelHandle>(commContext->channelHandles[peer]);
    // The ordinary AICore interfaces require a temporary UB area of at least
    // 512 bytes.  The all-reduce mHC pool has this space at its head and it is
    // reused by later CAPI stages after CommDrain.
    constexpr uint32_t kHcommScratchBytes = 512U;
    LocalTensor<uint8_t> hcommTensor(
        TPosition::VECOUT, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(hcommWorkspace)), kHcommScratchBytes);
    state.hcomm.Init(hcommTensor, kHcommScratchBytes);
    CommCoreRun(peer, rankId, baseTag, payloadBytes, localDataAddr, commContext->commBufferAddrs[peer], state.channel,
                state.hcomm);
}

__aicore__ inline void CommDrain(CommState26& state)
{
    state.hcomm.Drain(state.channel);
}

__aicore__ inline void CalcCoreReduce(uint32_t calcId, uint32_t calcAivNum, uint32_t rankId, uint32_t rankNum,
                                      uint64_t baseTag, uint32_t totalSegments, uint64_t localDataAddr,
                                      uint64_t localRecvAddr, uint64_t localNotifyAddr, uint64_t localAccAddr,
                                      __ubuf__ uint8_t* ubPool)
{
    uint32_t segStart;
    uint32_t segEnd;
    CalcSegRange(calcId, calcAivNum, totalSegments, segStart, segEnd);
    const uint32_t segCount = segEnd - segStart;
    if (segCount == 0U) {
        return;
    }
    const uint32_t segElems = segCount * kElemsPerSegment;
    const uint64_t segOffset = static_cast<uint64_t>(segStart) * kElemsPerSegment;
    const uint64_t segBytes = static_cast<uint64_t>(segElems) * sizeof(uint16_t);
    const uint64_t half = baseTag & 1U;
    const uint64_t dataHalfBytes = DATA_BYTES;

    // AR carve from the pool base (32B aligned: segElems is a whole number
    // of 128-elem / 256B segments, so every offset below is 256B aligned):
    //   peer[rankId==0..rankNum) | init | acc (FP32)
    __ubuf__ bfloat16_t* init =
        reinterpret_cast<__ubuf__ bfloat16_t*>(ubPool + MAX_RANKS * segElems * sizeof(uint16_t));
    __ubuf__ float* acc = reinterpret_cast<__ubuf__ float*>(ubPool + (MAX_RANKS + 1U) * segElems * sizeof(uint16_t));

    __gm__ bfloat16_t* local = reinterpret_cast<__gm__ bfloat16_t*>(localDataAddr) + segOffset;
    asc_copy_gm2ub(reinterpret_cast<__ubuf__ void*>(init), local, static_cast<uint32_t>(segBytes));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(rankId));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(rankId));
    asc_vf_call<InitAccVF<bfloat16_t>>(init, acc, static_cast<uint16_t>(segElems / kVfLanes));

    const uint64_t expected = NOTIFY_READY_BASE + baseTag;
    uint32_t pending = ((1U << rankNum) - 1U) ^ (1U << rankId);
    while (pending != 0U) {
        for (uint32_t k = 0; k + 1U < rankNum; ++k) {
            const uint32_t peer = PeerOfIndex(k, rankId);
            const uint32_t bit = 1U << peer;
            if ((pending & bit) == 0U) {
                continue;
            }
            __gm__ uint64_t* notify =
                reinterpret_cast<__gm__ uint64_t*>(localNotifyAddr + (half * MAX_RANKS + peer) * NOTIFY_SLOT_BYTES);
            if (asc_load_dev(notify) != expected) {
                continue;
            }
            __gm__ bfloat16_t* peerSrc =
                reinterpret_cast<__gm__ bfloat16_t*>(localRecvAddr + (half * MAX_RANKS + peer) * dataHalfBytes) +
                segOffset;
            __ubuf__ bfloat16_t* peerBuf = reinterpret_cast<__ubuf__ bfloat16_t*>(
                ubPool + static_cast<uint64_t>(peer) * segElems * sizeof(uint16_t));
            asc_copy_gm2ub_align(peerBuf, peerSrc, 1U, static_cast<uint32_t>(segBytes), 0U, 0U, false,
                                 asc_load_l2_cache_mode::NOTALLOC_DROP, 0U, 0U);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(peer));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(peer));
            asc_vf_call<ReduceAddOneVF<bfloat16_t>>(peerBuf, acc, static_cast<uint16_t>(segElems / kVfLanes));
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(peer));
            pending &= ~bit;
        }
    }
    for (uint32_t k = 0; k + 1U < rankNum; ++k) {
        asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(PeerOfIndex(k, rankId)));
    }
    __gm__ float* accGm = reinterpret_cast<__gm__ float*>(localAccAddr) + segOffset;
    asc_copy_ub2gm(accGm, reinterpret_cast<__ubuf__ void*>(acc), static_cast<uint32_t>(segElems * sizeof(float)));
    asc_sync_pipe(PIPE_MTE3);
}

__aicore__ inline void StoreReducedBf16(uint32_t calcId, uint32_t calcAivNum, uint32_t totalSegments,
                                        uint64_t reducedAddr, __ubuf__ uint8_t* ubPool)
{
    uint32_t segStart;
    uint32_t segEnd;
    CalcSegRange(calcId, calcAivNum, totalSegments, segStart, segEnd);
    const uint32_t segCount = segEnd - segStart;
    if (segCount == 0U) {
        return;
    }
    const uint32_t segElems = segCount * kElemsPerSegment;
    const uint64_t segOffset = static_cast<uint64_t>(segStart) * kElemsPerSegment;
    // Same AR carve as CalcCoreReduce: acc stays live across the AIV-wide
    // reduce-done barrier (its GM write + PIPE_MTE3 drain finished before
    // the barrier), output overlays the dead init slot.
    __ubuf__ float* acc = reinterpret_cast<__ubuf__ float*>(ubPool + (MAX_RANKS + 1U) * segElems * sizeof(uint16_t));
    __ubuf__ bfloat16_t* output =
        reinterpret_cast<__ubuf__ bfloat16_t*>(ubPool + MAX_RANKS * segElems * sizeof(uint16_t));
    asc_vf_call<ConvertAccToBf16VF>(acc, output, static_cast<uint16_t>(segElems / kVfLanes));
    __gm__ bfloat16_t* reducedGm = reinterpret_cast<__gm__ bfloat16_t*>(reducedAddr) + segOffset;
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
    asc_copy_ub2gm(reducedGm, reinterpret_cast<__ubuf__ void*>(output),
                   static_cast<uint32_t>(segElems * sizeof(uint16_t)));
    asc_sync_pipe(PIPE_MTE3);
}

} // namespace AllReduceMhcNorm

extern "C" __global__ __aicore__ void all_reduce_mhc_norm(GM_ADDR commContext, GM_ADDR hOut, GM_ADDR residual,
                                                          GM_ADDR comb, GM_ADDR post, GM_ADDR fn, GM_ADDR scale,
                                                          GM_ADDR base, GM_ADDR pre, GM_ADDR weight, GM_ADDR reduced,
                                                          GM_ADDR z, GM_ADDR y, GM_ADDR newPost, GM_ADDR newComb,
                                                          GM_ADDR newPre, GM_ADDR norm, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tilingData, tiling);
    asc_init();
    using namespace AllReduceMhcNorm;
    using namespace FusedMhcPreNorm;
    const uint32_t tokenCount = tilingData.tokenCount;
    const uint32_t payloadBytes = tokenCount * MHC_D * sizeof(uint16_t);
    const uint32_t totalSegments = payloadBytes / kAlignBytes;

    uint32_t rankId = 0U;
    uint32_t rankNum = 0U;
    uint32_t allAivNum = 0U;
    uint32_t aicCount = 0U;
    float normEps = 1.0e-20f;
    float hcEps = 1.0e-6f;
    uint32_t sinkhornIters = 20U;
    uint64_t baseTag = 0U;
    uint64_t phaseStateAddr = 0U;

    // ---- Unified on-chip memory pools ----
    // One pool per address space; every stage carves sub-views by offsets so
    // phases separated by the required pipeline dependencies overlay storage:
    //   AR phase  : peer slots | init slot | FP32 accumulator (<= 53248B)
    //   CAPI PostProject: b|c|p|a|ss|zo|yo|nz (offset 0) + r@kPostUbNoRBytes
    //   Finish    : parts|squares|scale|base|coeff or y|weight|out|reduce
    // The pool holds the LARGEST single stage, not the sum. Every carve
    // boundary is 32B aligned (static_assert in mhc_post_project.h and the
    // natural segment sizes below).
    //
    // One SINGLE kernel-scope UB pool: per-scope re-declarations would become
    // distinct buffers, breaking cross-stage hand-off inside the same core
    // (the AR acc -> StoreReducedBf16 conversion depends on this). The
    // kernel-scope declaration is the unified-reuse contract. The pool size
    // follows the largest carve, including the FP32 PostProject input.
    constexpr uint32_t kPostUb = (kPostUbRegionBytes + 31U) / 32U * 32U;
    constexpr uint32_t kFinishUb = (kFinishUbRegionBytes + 31U) / 32U * 32U;
    constexpr uint32_t kUbPoolBytes =
        FUSED_UB_WORKSPACE_BYTES > kPostUb ?
            (FUSED_UB_WORKSPACE_BYTES > kFinishUb ? FUSED_UB_WORKSPACE_BYTES : kFinishUb) :
            (kPostUb > kFinishUb ? kPostUb : kFinishUb);
    static_assert(kUbPoolBytes % 32U == 0U, "UB pool size must be 32B aligned");
    alignas(32) __ubuf__ uint8_t ubPool[kUbPoolBytes];
    // L1 pool shared by the AIC and its two AIVs of the same block: the NZ
    // tile staging (l1x, producer AIVs), the four-stream fn staging (l1w,
    // AIC prefetch), and the two subs' r staging (l1r, consumed by the
    // PostProjectPrefetch L1->UB push). L0 buffers are shared by both
    // PostProjectCube template instantiations and double-buffered on AIC.
    __cbuf__ float l1Pool[kL1PoolFloats];
    __cbuf__ float* l1x = l1Pool;
    __cbuf__ float* l1w = l1Pool + 16U * 4U * kTile;
    __cbuf__ uint8_t* l1r = reinterpret_cast<__cbuf__ uint8_t*>(l1Pool) + kL1PoolFloats * 4U - kL1rBytes;
    __ca__ float sharedL0A[2 * 16 * kTile];
    __cb__ float sharedL0B[2 * 32 * kTile];
    __cc__ float sharedL0C[16 * 32];
    __gm__ float* reducedInput = nullptr;

    if ASC_IS_AIV {
        const __gm__ CommContext* gmContext = reinterpret_cast<const __gm__ CommContext*>(commContext);
        allAivNum = tilingData.aivNum;
        rankNum = gmContext->rankSize;
        aicCount = allAivNum / 2U;
        const uint32_t commAivNum = rankNum - 1U;
        const uint32_t calcAivNum = allAivNum - commAivNum;
        const uint32_t aivId = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const bool isCalc = aivId < calcAivNum;
        const bool isComm = aivId >= calcAivNum && aivId < allAivNum;

        // The GM-to-UB copy pads its destination to a 32B boundary. Keep
        // that padding in UB while reading only the 1032B context from GM.
        constexpr uint32_t kContextUbBytes = (sizeof(CommContext) + 31U) / 32U * 32U;
        alignas(32) __ubuf__ uint8_t contextUbStorage[kContextUbBytes];
        const __ubuf__ CommContext* contextUb = reinterpret_cast<const __ubuf__ CommContext*>(contextUbStorage);
        uint64_t commMemBase = 0U;
        uint64_t localAccAddr = reinterpret_cast<uint64_t>(workspace) + ACC_OFFSET;
        if (isComm) {
            asc_copy_gm2ub_align(contextUbStorage, reinterpret_cast<__gm__ uint8_t*>(commContext), sizeof(CommContext));
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
            rankId = contextUb->rankId;
            rankNum = contextUb->rankSize;
            allAivNum = tilingData.aivNum;
            commMemBase = contextUb->commBufferAddrs[rankId];
            phaseStateAddr = commMemBase + PHASE_OFFSET;
        } else {
            rankId = gmContext->rankId;
            rankNum = gmContext->rankSize;
            commMemBase = gmContext->commBufferAddrs[rankId];
            phaseStateAddr = commMemBase + PHASE_OFFSET;
        }
        baseTag = LoadPhase(phaseStateAddr);
        normEps = tilingData.normEps;
        hcEps = tilingData.hcEps;
        sinkhornIters = tilingData.sinkhornIters;
        const uint64_t localNotifyAddr = commMemBase + NOTIFY_BASE_OFFSET;
        const uint64_t reducedAddr =
            reduced != nullptr ? reinterpret_cast<uint64_t>(reduced) : reinterpret_cast<uint64_t>(hOut);
        const uint64_t localDataAddr = reinterpret_cast<uint64_t>(hOut);
        reducedInput = reinterpret_cast<__gm__ float*>(localAccAddr);
        CommState26 commState;
        if (isCalc) {
            CalcCoreReduce(aivId, calcAivNum, rankId, rankNum, baseTag, totalSegments, localDataAddr, commMemBase,
                           localNotifyAddr, localAccAddr, ubPool);
        }
        if (isComm) {
            const uint32_t commIdx = aivId - calcAivNum;
            __ubuf__ uint8_t* hcommWorkspace = ubPool;
            CommSubmit(commState, contextUb, commIdx, rankId, baseTag, payloadBytes, localDataAddr, hcommWorkspace);
        }
        // All FP32 accumulator writes precede this arrive. Every AIV's
        // PostProject MTE2 reads wait for the complete accumulator in GM.
        asc_sync_inter_arrive(PIPE_MTE3, INTER_FLAG_REDUCE_DONE);
        asc_sync_inter_wait(PIPE_MTE2, INTER_FLAG_REDUCE_DONE);
        if (isComm) {
            CommDrain(commState);
        }
        if (isCalc) {
            StoreReducedBf16(aivId, calcAivNum, totalSegments, reducedAddr, ubPool);
        }
        // PostProject MTE2 reuses the AR/HCOMM UB prefix. Wait for all prior
        // MTE3 reads of that prefix, including the BF16 output and SQ writes.
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        // Also finish the CQ MTE2 wave before the first PostProject copy-in.
        asc_sync_pipe(PIPE_MTE2);
    }
    if ASC_IS_AIC {
        // AIC only needs the launch-wide AIV count for its tile partitioning.
        allAivNum = tilingData.aivNum;
        aicCount = allAivNum / 2U;
        // AIC early load, issued while the AIVs are still in their AR wave
        // (scheme 24 pattern): both subs' r rows into L1, then the four-stream
        // fn ND2NZ prefetch, then the MTE2 drain, the L1->UB r push, and the
        // mode-4 intra notify — the complete r GM->L1->UB path ends here,
        // before PostProject consumes r. Helper blocks recompute tiles 0..4
        // and take the same path.
        const uint32_t physicalBlockAic = static_cast<uint32_t>(AscendC::GetBlockIdx());
        const bool publishAic = physicalBlockAic < kSplits;
        const uint32_t ppBlock = publishAic ? physicalBlockAic : physicalBlockAic - kSplits;
        const uint32_t extraAic = aicCount - kSplits;
        const uint32_t coeffStartAic = publishAic ? 0U : 16U;
        const uint16_t coeffCountAic = publishAic ? (ppBlock < extraAic ? 16U : 24U) : 8U;
        if (ppBlock < kSplits - 1U) {
            PostProjectPrefetch<kTile>(ppBlock, reinterpret_cast<__gm__ bfloat16_t*>(residual),
                                       reinterpret_cast<__gm__ float*>(fn), l1w, l1r, ubPool, coeffStartAic,
                                       coeffCountAic, tokenCount);
        } else {
            PostProjectPrefetch<kTail>(ppBlock, reinterpret_cast<__gm__ bfloat16_t*>(residual),
                                       reinterpret_cast<__gm__ float*>(fn), l1w, l1r, ubPool, coeffStartAic,
                                       coeffCountAic, tokenCount);
        }
        // Prefetch already orders MTE2 into MTE1. Complete the residual
        // L1->UB pushes and their mode-4 notifications before reusing MTE1.
        asc_sync_pipe(PIPE_MTE1);
    }

    uint32_t physicalBlock = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t sub = static_cast<uint32_t>(AscendC::GetSubBlockIdx());
    if ASC_IS_AIV {
        physicalBlock /= static_cast<uint32_t>(AscendC::GetSubBlockNum());
    }
    const bool publish = physicalBlock < kSplits;
    const uint32_t extra = aicCount - kSplits;
    const uint32_t block = publish ? physicalBlock : physicalBlock - kSplits;
    const uint32_t coeffStart = publish ? 0U : 16U;
    const uint16_t coeffCount = publish ? (block < extra ? 16U : 24U) : 8U;
    __gm__ float* partial =
        reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) + PARTIAL_OFFSET);
    __gm__ float* square =
        reinterpret_cast<__gm__ float*>(reinterpret_cast<__gm__ uint8_t*>(workspace) + SQUARE_OFFSET);

    if ASC_IS_AIV {
        // Same single kernel-scope ubPool carved above: PostProject reuses
        // the pool from offset 0 after the AIV MTE3->MTE2 hand-off above;
        // r was already pushed by the AIC into the
        // dedicated 32B-aligned slice at kPostUbNoRBytes during the AR wave
        // (mode-4 intra notify from PostProjectPrefetch guards the read).
        if (block < kSplits - 1U) {
            PostProjectVector<kTile>(block, sub, reinterpret_cast<__gm__ float*>(comb), reducedInput,
                                     reinterpret_cast<__gm__ float*>(post), reinterpret_cast<__gm__ float*>(pre),
                                     reinterpret_cast<__gm__ bfloat16_t*>(z), reinterpret_cast<__gm__ bfloat16_t*>(y),
                                     square, l1x, ubPool, publish, tokenCount);
        } else {
            PostProjectVector<kTail>(block, sub, reinterpret_cast<__gm__ float*>(comb), reducedInput,
                                     reinterpret_cast<__gm__ float*>(post), reinterpret_cast<__gm__ float*>(pre),
                                     reinterpret_cast<__gm__ bfloat16_t*>(z), reinterpret_cast<__gm__ bfloat16_t*>(y),
                                     square, l1x, ubPool, publish, tokenCount);
        }
        MixedBarrier();
        const uint32_t aivId = static_cast<uint32_t>(AscendC::GetBlockIdx());
        for (uint32_t row = aivId; row < 2U * tokenCount; row += allAivNum) {
            if (row < tokenCount) {
                FinishCoefficients(row, partial, square, reinterpret_cast<__gm__ float*>(scale),
                                   reinterpret_cast<__gm__ float*>(base), reinterpret_cast<__gm__ float*>(newPre),
                                   reinterpret_cast<__gm__ float*>(newPost), reinterpret_cast<__gm__ float*>(newComb),
                                   normEps, hcEps, sinkhornIters, ubPool);
            } else {
                FinishNorm(row - tokenCount, reinterpret_cast<__gm__ bfloat16_t*>(y),
                           reinterpret_cast<__gm__ bfloat16_t*>(weight), reinterpret_cast<__gm__ bfloat16_t*>(norm),
                           normEps, ubPool);
            }
        }
    }
    if ASC_IS_AIC {
        if (block < kSplits - 1U) {
            PostProjectCube<kTile>(block, partial, l1x, l1w, sharedL0A, sharedL0B, sharedL0C, coeffStart, coeffCount);
        } else {
            PostProjectCube<kTail>(block, partial, l1x, l1w, sharedL0A, sharedL0B, sharedL0C, coeffStart, coeffCount);
        }
        MixedBarrier();
    }

    // Every AIV has read this launch's tag before the AR barrier. The writer
    // reaches this point after the AIC-wide PostProject join. Kernel completion
    // orders all Finish writes before the next launch on the same stream.
    if ASC_IS_AIV {
        const uint32_t aivId = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (aivId == allAivNum - 1U) {
            StorePhase(phaseStateAddr, baseTag + 1U);
        }
    }
}
