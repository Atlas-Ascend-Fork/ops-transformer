/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_FULLMESH_URMA_COMBINE_H
#define MEGA_MOE_FULLMESH_URMA_COMBINE_H

#include "../common/mega_moe_hcomm_version.h"

#if defined(MEGA_MOE_ARCH35_DEVICE) && defined(ENABLE_MEGA_MOE_LAYERED_KERNEL)
#include "mega_moe_gmm2_combine.h"

namespace MegaMoeImpl::GmmKernel {

constexpr uint32_t FULL_MESH_READY_GROUPS = 2U;
constexpr uint32_t FULL_MESH_BATCH_ROWS = 64U;
constexpr uint32_t FULL_MESH_QUEUE_SLOTS = 32U;
constexpr uint32_t FULL_MESH_BATCH_BYTES = FULL_MESH_BATCH_ROWS * HCOMM_BATCH_WQE_BYTES;
constexpr uint32_t FULL_MESH_ROUTE_WORDS = ALIGN_32 / sizeof(int32_t);
constexpr uint32_t FULL_MESH_SRC_ADDR_WORD = 0U;
constexpr uint32_t FULL_MESH_DST_ADDR_WORD = 1U;
constexpr uint32_t FULL_MESH_ADDR_RECORD_WORDS = 2U;
constexpr uint32_t FULL_MESH_ADDRESS_BYTES = FULL_MESH_BATCH_ROWS * FULL_MESH_ADDR_RECORD_WORDS * sizeof(uint64_t);
constexpr uint32_t FULL_MESH_WQE_ALIGNMENT = 1024U;
static_assert(TOPK_INDEX < FULL_MESH_ROUTE_WORDS && RANK_ID < FULL_MESH_ROUTE_WORDS &&
              TOKEN_ID < FULL_MESH_ROUTE_WORDS);

struct FullMeshCombineQueue {
    CombineUrmaQueue inFlight{};
    __ubuf__ uint64_t* addresses = nullptr;
    uint64_t jetty = 0U;
    uint64_t window = 0U;
    uint32_t peer = UINT32_MAX;
    uint32_t stagedRows = 0U;
};

struct FullMeshUrmaCombinePending {
    const __gm__ Mc2Aclnn::UrmaContext* context = nullptr;
    __gm__ int32_t* consumed[COMBINE_URMA_MAX_PENDING_GROUPS]{};
    FullMeshCombineQueue queues[FULL_MESH_QUEUE_SLOTS]{};
    WaveCombineBufferConfig rowConfig{};
    WaveCombineScratch scratch{};
    uint32_t writerCount = 0U;
    uint32_t queueCount = 0U;
    uint32_t scratchAddr = 0U;
    uint32_t wqeAddr = 0U;
    uint32_t batches = 0U;
    uint32_t stagedGroups = 0U;
};

__aicore__ inline uint32_t GetFullMeshCombineConsumerCount(uint32_t peers, uint32_t writers, uint32_t nTiles)
{
    if (peers > writers) {
        return writers;
    }
    const uint32_t activeWriters = writers / peers * peers;
    if (nTiles < peers) {
        return peers;
    }
    return nTiles < activeWriters ? nTiles : activeWriters;
}

__aicore__ inline void BindFullMeshPeer(const MoeStageCommonConfig& common, const FullMeshUrmaCombinePending& pending,
                                        FullMeshCombineQueue& queue, uint32_t peer, uint32_t lane)
{
    const uint32_t hostLanes =
        common.worldSize <= pending.context->writers ? pending.context->writers / common.worldSize : 1U;
    const uint32_t peerSlot = peer < common.rankId ? peer : peer - 1U;
    const auto* queueTable = reinterpret_cast<const __gm__ uint64_t*>(pending.context->queueTableAddr);
    queue.jetty = queueTable[peerSlot * hostLanes + lane];
    queue.window = pending.context->remoteWindows[peer];
    queue.peer = peer;
}

__aicore__ inline void InitFullMeshCombineBuffers(const MoeStageCommonConfig& common, uint32_t consumers,
                                                  uint32_t writers, FullMeshUrmaCombinePending& pending)
{
    // 元数据最多覆盖一个 M 行组，本卡行槽受 Wave Combine 的 UB 预算约束。
    constexpr uint32_t maxRowBufferEnd = L1_TILE_M_256 * ALIGN_32 + (WAVE_COMBINE_UB_LIMIT - WAVE_COMBINE_UB_BASE);
    constexpr uint32_t maxScratchAddr = MemoryLayoutDetail::CeilAlign(maxRowBufferEnd, COMBINE_URMA_SCRATCH_BYTES);
    constexpr uint32_t maxWqeAddr =
        MemoryLayoutDetail::CeilAlign(maxScratchAddr + COMBINE_URMA_SCRATCH_BYTES, FULL_MESH_WQE_ALIGNMENT);
    static_assert(
        maxWqeAddr + FULL_MESH_BATCH_BYTES + FULL_MESH_QUEUE_SLOTS * FULL_MESH_ADDRESS_BYTES <= LAYERED_USABLE_UB_BYTES,
        "FullMesh Combine UB layout exceeds available space");

    pending.writerCount = writers;
    const uint32_t ep = common.worldSize;
    const uint32_t writer = MegaMoeHardwarePolicy::GetAicBlockIdx();
    const uint32_t lanes = writers / ep;
    if (lanes != 0U && writer / lanes >= ep) {
        return;
    }
    const uint32_t peerSlots = lanes != 0U ? 1U : Ops::Base::CeilDiv(ep, writers);
    pending.queueCount = peerSlots < FULL_MESH_QUEUE_SLOTS ? peerSlots : FULL_MESH_QUEUE_SLOTS;

    // 首轮 Dispatch 已结束。后续 Dispatch 从 GM 恢复前缀，可以复用这段 UB。
    const uint32_t maxRows =
        lanes != 0U ? Ops::Base::CeilDiv(static_cast<uint32_t>(L1_TILE_M_256), consumers / ep) : L1_TILE_M_256;
    pending.scratch.metaInfoTensor = reinterpret_cast<__ubuf__ int32_t*>(0U);
    uint32_t nextAddr = maxRows * ALIGN_32;
    const bool canSendLocal = lanes != 0U ? writer < lanes : writer == 0U;
    if (canSendLocal) {
        pending.rowConfig = InitWaveCombineBuffers(COMBINE_NO_QUANT, common, pending.scratch);
        pending.scratch.metaInfoTensor = reinterpret_cast<__ubuf__ int32_t*>(0U);
        pending.scratch.rowBufferTensor = reinterpret_cast<__ubuf__ bfloat16_t*>(nextAddr);
        nextAddr += pending.rowConfig.rowBufferCount * pending.rowConfig.slotStrideBytes;
    }
    if (canSendLocal && lanes != 0U) {
        return;
    }
    pending.scratchAddr = Ops::Base::CeilAlign(nextAddr, COMBINE_URMA_SCRATCH_BYTES);
    pending.wqeAddr = Ops::Base::CeilAlign(pending.scratchAddr + COMBINE_URMA_SCRATCH_BYTES, FULL_MESH_WQE_ALIGNMENT);
    const uint32_t addressPool = pending.wqeAddr + FULL_MESH_BATCH_BYTES;
    // 每个暂存区容纳一整批地址。批满提交后从该区起点继续写，无需逐行检查全池容量。
    for (uint32_t slot = 0; slot < pending.queueCount; ++slot) {
        pending.queues[slot].addresses =
            reinterpret_cast<__ubuf__ uint64_t*>(addressPool + slot * FULL_MESH_ADDRESS_BYTES);
    }
    if (lanes != 0U) {
        const uint32_t peer = (common.rankId + writer / lanes) % ep;
        BindFullMeshPeer(common, pending, pending.queues[0], peer, writer % lanes);
    }
}

__aicore__ inline void InitFullMeshHcomm(Hcomm<COMM_PROTOCOL_UB_CTP>& comm, const FullMeshUrmaCombinePending& pending)
{
    comm.Init(LocalTensor<uint8_t>(TPosition::VECCALC, pending.scratchAddr, COMBINE_URMA_SCRATCH_BYTES),
              COMBINE_URMA_SCRATCH_BYTES);
}

__aicore__ inline bool TrySubmitFullMeshRows(Hcomm<COMM_PROTOCOL_UB_CTP>& comm, uint32_t rowBytes,
                                             const FullMeshUrmaCombinePending& pending, FullMeshCombineQueue& queue)
{
    const auto jetty = static_cast<MultiChannelHandle>(queue.jetty);
    const auto buffer = LocalTensor<uint8_t>(TPosition::VECCALC, pending.wqeAddr, FULL_MESH_BATCH_BYTES);
    auto* window = reinterpret_cast<GM_ADDR>(queue.window);
    auto* addresses = queue.addresses;
    uint32_t remaining = queue.stagedRows;
    while (remaining != 0U) {
        auto batch = comm.MakeBatchHandle(jetty, buffer, FULL_MESH_BATCH_BYTES, window);
        const uint32_t sqDepth = batch.handle.sq_context.contextInfo.ubJfs.sqDepth;
        const uint32_t cqDepth = batch.handle.cq_context.contextInfo.ubJfc.cqDepth;
        const uint32_t rows = remaining < sqDepth ? remaining : sqDepth - 1U;
        auto& inFlight = queue.inFlight;
        if (inFlight.rows + rows >= sqDepth || inFlight.submissions + 1U >= cqDepth) {
            if (!TryDrainCombineUrmaQueue(comm, inFlight)) {
                return false;
            }
            batch = comm.MakeBatchHandle(jetty, buffer, FULL_MESH_BATCH_BYTES, window);
        }
        for (uint32_t row = 0; row < rows; ++row) {
            auto* srcAddr = reinterpret_cast<GM_ADDR>(addresses[FULL_MESH_SRC_ADDR_WORD]);
            auto* dstAddr = reinterpret_cast<GM_ADDR>(addresses[FULL_MESH_DST_ADDR_WORD]);
            addresses += FULL_MESH_ADDR_RECORD_WORDS;
            comm.GetHandleRef(batch, 0U, window);
            if (row + 1U == rows) {
                comm.WriteNbi<COMBINE_URMA_TAIL>(batch.handle, dstAddr, srcAddr, rowBytes);
            } else {
                comm.WriteNbi<COMBINE_URMA_WRITE>(batch.handle, dstAddr, srcAddr, rowBytes);
            }
        }
        const int32_t status = comm.BatchCommit(batch);
        if (status != HCOMM_SUCCESS) {
            AscendC::printf("FullMesh Combine submission failed: %d\n", status);
            AscendC::Trap();
            return false;
        }
        inFlight.channel = batch.handle.channelHandle;
        inFlight.rows += rows;
        ++inFlight.submissions;
        remaining -= rows;
    }
    queue.stagedRows = 0U;
    return true;
}

__aicore__ inline bool TryFlushFullMeshBatches(const MoeStageCommonConfig& common, FullMeshUrmaCombinePending& pending)
{
    if (pending.stagedGroups == 0U) {
        return true;
    }
    Hcomm<COMM_PROTOCOL_UB_CTP> comm;
    InitFullMeshHcomm(comm, pending);
    const uint32_t rowBytes = common.tokenHiddenDim * sizeof(bfloat16_t);
    for (uint32_t slot = 0; slot < pending.queueCount; ++slot) {
        auto& queue = pending.queues[slot];
        if (queue.stagedRows != 0U && !TrySubmitFullMeshRows(comm, rowBytes, pending, queue)) {
            return false;
        }
    }
    pending.stagedGroups = 0U;
    return true;
}

__aicore__ inline bool TryRetireFullMeshUrmaCombine(FullMeshUrmaCombinePending& pending)
{
    if (pending.batches == 0U) {
        return true;
    }
    Hcomm<COMM_PROTOCOL_UB_CTP> comm;
    InitFullMeshHcomm(comm, pending);
    for (uint32_t slot = 0; slot < pending.queueCount; ++slot) {
        auto& queue = pending.queues[slot].inFlight;
        if (queue.channel != 0U && !TryDrainCombineUrmaQueue(comm, queue)) {
            return false;
        }
    }
    for (uint32_t batch = 0; batch < pending.batches; ++batch) {
        if (pending.consumed[batch] != nullptr) {
            atomicAdd(pending.consumed[batch], int32_t(1));
        }
    }
    GmDataBarrier();
    pending.batches = 0U;
    return true;
}

template <bool SharesPeers>
__aicore__ inline bool TryPrepareFullMeshQueue(const MoeStageCommonConfig& common, FullMeshUrmaCombinePending& pending,
                                               FullMeshCombineQueue& queue, uint32_t destinationRank, uint32_t rowBytes)
{
    if constexpr (SharesPeers) {
        const bool destinationChanged = queue.peer != destinationRank;
        if (destinationChanged) {
            // 核数较少且对端数超过跟踪槽数时，复用前完成原对端的请求。
            const bool hasBoundPeer = queue.peer != UINT32_MAX;
            if (hasBoundPeer) {
                Hcomm<COMM_PROTOCOL_UB_CTP> comm;
                InitFullMeshHcomm(comm, pending);
                if (queue.stagedRows != 0U && !TrySubmitFullMeshRows(comm, rowBytes, pending, queue)) {
                    return false;
                }
                if (queue.inFlight.channel != 0U && !TryDrainCombineUrmaQueue(comm, queue.inFlight)) {
                    return false;
                }
            }
            BindFullMeshPeer(common, pending, queue, destinationRank, 0U);
            return true;
        }
    }
    if (queue.stagedRows == FULL_MESH_BATCH_ROWS) {
        Hcomm<COMM_PROTOCOL_UB_CTP> comm;
        InitFullMeshHcomm(comm, pending);
        return TrySubmitFullMeshRows(comm, rowBytes, pending, queue);
    }
    return true;
}

struct FullMeshMGroupSends {
    bool localSent = false;
    bool remoteStaged = false;
};

enum class FullMeshSendMode {
    FIXED_LOCAL,
    FIXED_REMOTE,
    SHARED_PEERS
};

__aicore__ inline void SendFullMeshLocalRow(const MoeStageCommonConfig& common, const Params& params,
                                            FullMeshUrmaCombinePending& pending, GM_ADDR output, uint32_t tokenRow,
                                            __ubuf__ int32_t* meta, uint32_t rowSequence)
{
    const auto& rowConfig = pending.rowConfig;
    const uint32_t rowSlot = rowSequence % rowConfig.rowBufferCount;
    const uint64_t sendOffset = params.communication.layout.combineSend.offsetBytes;
    auto* outputRows = reinterpret_cast<__gm__ bfloat16_t*>(output);
    if (rowSequence >= rowConfig.rowBufferCount) {
        SendWaveCombineToken<true>(COMBINE_NO_QUANT, common, rowConfig, pending.scratch, params, outputRows, sendOffset,
                                   tokenRow, meta, rowSlot);
    } else {
        SendWaveCombineToken<false>(COMBINE_NO_QUANT, common, rowConfig, pending.scratch, params, outputRows,
                                    sendOffset, tokenRow, meta, rowSlot);
    }
}

template <FullMeshSendMode Mode>
__aicore__ inline bool TryStageFullMeshRows(const MoeStageCommonConfig& common, const Params& params,
                                            FullMeshUrmaCombinePending& pending, GM_ADDR output, WorkRange rows,
                                            uint32_t destinationRank, uint32_t& rowSequence, FullMeshMGroupSends& sends)
{
    constexpr bool sharesPeers = Mode == FullMeshSendMode::SHARED_PEERS;
    constexpr bool handlesLocalRows = Mode == FullMeshSendMode::FIXED_LOCAL || sharesPeers;
    constexpr bool handlesRemoteRows = Mode == FullMeshSendMode::FIXED_REMOTE || sharesPeers;
    const auto& layout = params.communication.layout;
    const uint32_t rowBytes = common.tokenHiddenDim * sizeof(bfloat16_t);
    const uint32_t writer = MegaMoeHardwarePolicy::GetAicBlockIdx();
    auto& fixedQueue = pending.queues[0];
    auto* fixedAddresses = fixedQueue.addresses;
    const uint64_t remoteCombineOffset = layout.combineSend.offsetBytes + EXCEPTION_DUMP_REGION_SIZE;
    const uint64_t fixedDstBase = fixedQueue.window + remoteCombineOffset;
    bool needsCredit = pending.batches >= COMBINE_URMA_MAX_PENDING_GROUPS;
    uint64_t srcAddr = reinterpret_cast<uint64_t>(output) + static_cast<uint64_t>(rows.start) * rowBytes;
    for (uint32_t row = 0; row < rows.count; ++row, srcAddr += rowBytes) {
        auto* meta = pending.scratch.metaInfoTensor + row * FULL_MESH_ROUTE_WORDS;
        const auto route = CombineImpl::LoadCombineTokenRoute(meta, 0U);
        uint32_t queueSlot = 0U;
        if constexpr (sharesPeers) {
            const uint32_t relativeDstRank = (route.dstRankId + common.worldSize - common.rankId) % common.worldSize;
            if (relativeDstRank % pending.writerCount != writer) {
                continue;
            }
            queueSlot = (relativeDstRank / pending.writerCount) % pending.queueCount;
        } else if (route.dstRankId != destinationRank) {
            continue;
        }
        if constexpr (handlesLocalRows) {
            if (Mode == FullMeshSendMode::FIXED_LOCAL || route.dstRankId == common.rankId) {
                SendFullMeshLocalRow(common, params, pending, output, rows.start + row, meta, rowSequence);
                ++rowSequence;
                sends.localSent = true;
                continue;
            }
        }
        if constexpr (handlesRemoteRows) {
            if (needsCredit) {
                if (!TryFlushFullMeshBatches(common, pending)) {
                    return false;
                }
                if (!TryRetireFullMeshUrmaCombine(pending)) {
                    return false;
                }
                needsCredit = false;
            }
            auto& queue = sharesPeers ? pending.queues[queueSlot] : fixedQueue;
            if (!TryPrepareFullMeshQueue<sharesPeers>(common, pending, queue, route.dstRankId, rowBytes)) {
                return false;
            }
            auto* addresses = sharesPeers ? queue.addresses : fixedAddresses;
            const uint64_t dstBase = sharesPeers ? queue.window + remoteCombineOffset : fixedDstBase;
            auto* entry = addresses + queue.stagedRows * FULL_MESH_ADDR_RECORD_WORDS;
            entry[FULL_MESH_SRC_ADDR_WORD] = srcAddr;
            entry[FULL_MESH_DST_ADDR_WORD] =
                dstBase + CombineImpl::GetCombineDstRowIndex(route, params) * layout.combineRowStrideBytes;
            ++queue.stagedRows;
            sends.remoteStaged = true;
        }
    }
    return true;
}

__aicore__ inline bool TryStageFullMeshMGroup(const MoeStageCommonConfig& common, const Params& params,
                                              const GMMAddrInfo& info, WorkRange rows, uint32_t lanesPerPeer,
                                              uint32_t destinationRank, uint32_t& rowSequence,
                                              FullMeshMGroupSends& sends)
{
    auto& pending = *info.fullMeshUrmaCombine;
    auto* metaGm = reinterpret_cast<__gm__ int32_t*>(info.metaInfoGlobal) + rows.start * META_INFO_SIZE;
    // Dispatch 可以交织来源卡，只搬路由字段并按实际目标选行。
    CopyGmToUb(pending.scratch.metaInfoTensor, metaGm,
               CopyRows{static_cast<uint16_t>(rows.count), ALIGN_32, META_INFO_SIZE * sizeof(int32_t), ALIGN_32});
    PipeNotify<PIPE_MTE2, PIPE_S>(0);
    PipeWait<PIPE_MTE2, PIPE_S>(0);
    if (lanesPerPeer == 0U) {
        return TryStageFullMeshRows<FullMeshSendMode::SHARED_PEERS>(common, params, pending, info.gmm2OutGlobal, rows,
                                                                    destinationRank, rowSequence, sends);
    }
    if (destinationRank == common.rankId) {
        return TryStageFullMeshRows<FullMeshSendMode::FIXED_LOCAL>(common, params, pending, info.gmm2OutGlobal, rows,
                                                                   destinationRank, rowSequence, sends);
    }
    return TryStageFullMeshRows<FullMeshSendMode::FIXED_REMOTE>(common, params, pending, info.gmm2OutGlobal, rows,
                                                                destinationRank, rowSequence, sends);
}

__aicore__ inline bool TryFinishFullMeshMGroup(const MoeStageCommonConfig& common, FullMeshUrmaCombinePending& pending,
                                               __gm__ int32_t* consumed, const FullMeshMGroupSends& sends)
{
    if (sends.localSent && consumed != nullptr) {
        PipeNotify<PIPE_MTE2, PIPE_S>(0);
        PipeWait<PIPE_MTE2, PIPE_S>(0);
    }
    if (sends.remoteStaged) {
        // 每个参与核按行组只归还一次信用，等其所有远端 WRITE 完成后再归还。
        pending.consumed[pending.batches++] = consumed;
        if (++pending.stagedGroups == FULL_MESH_READY_GROUPS) {
            return TryFlushFullMeshBatches(common, pending);
        }
    } else if (consumed != nullptr) {
        atomicAdd(consumed, int32_t(1));
        GmDataBarrier();
    }
    return true;
}

__aicore__ inline void CombineFullMeshByDestination(const MoeStageCommonConfig& common, const Params& params,
                                                    const GMMAddrInfo& info, uint32_t sliceRows, uint32_t nTiles)
{
    auto& pending = *info.fullMeshUrmaCombine;
    const uint32_t writer = MegaMoeHardwarePolicy::GetAicBlockIdx();
    const uint32_t ep = common.worldSize;
    const uint32_t lanesPerPeer = pending.writerCount / ep;
    const uint32_t destinationOffset = lanesPerPeer != 0U ? writer / lanesPerPeer : 0U;
    if (lanesPerPeer != 0U && destinationOffset >= ep) {
        return;
    }
    const uint32_t destinationRank = (common.rankId + destinationOffset) % ep;
    const uint32_t consumers = info.gmm2FullMeshConsumers;
    const uint32_t baseLanesPerPeer = consumers / ep;
    const uint32_t extraPeerCount = consumers % ep;
    const uint32_t writerLane = lanesPerPeer != 0U ? writer % lanesPerPeer : 0U;
    const uint64_t baseCounterSlot = GetMGroupCounterSlot(info.gmm2LogicalPaddedRow, info.gmm2OutputRingRows);
    const uint32_t readyTileTarget =
        CalcMGroupReadyTileTarget(info.gmm2LogicalPaddedRow, info.gmm2OutputRingRows, nTiles);
    const bool usesOutputRing = info.gmm2OutputRingRows != 0U;
    uint32_t rowSequence = 0U;
    for (uint32_t mGroupRowOffset = 0U; mGroupRowOffset < sliceRows; mGroupRowOffset += L1_TILE_M_256) {
        const uint32_t remaining = sliceRows - mGroupRowOffset;
        const uint32_t groupRows = remaining < L1_TILE_M_256 ? remaining : L1_TILE_M_256;
        WorkRange rows{0U, groupRows};
        if (lanesPerPeer != 0U) {
            const uint32_t mGroupIdx = (info.gmm2LogicalPaddedRow + mGroupRowOffset) / L1_TILE_M_256;
            const uint32_t lanesForGroup = baseLanesPerPeer + ((mGroupIdx + destinationOffset) % ep < extraPeerCount);
            const uint32_t laneInGroup = (writerLane + lanesPerPeer - mGroupIdx % lanesPerPeer) % lanesPerPeer;
            if (laneInGroup >= lanesForGroup) {
                continue;
            }
            rows = GetBalancedWorkRange(groupRows, {.jobIndex = laneInGroup, .totalJobs = lanesForGroup});
        }
        if (rows.count == 0U && !usesOutputRing) {
            continue;
        }
        const uint64_t counterSlot = baseCounterSlot + mGroupRowOffset / L1_TILE_M_256;
        auto* ready = info.gmm2ReadyTileCountByMGroup + counterSlot * INT_CACHELINE;
        auto* consumed =
            usesOutputRing ? info.ringReuse.gmm2ConsumedTileCountByMGroup + counterSlot * INT_CACHELINE : nullptr;
        const bool needsFlushBeforeWait =
            pending.stagedGroups > 0U && GmRead(ready) != static_cast<int32_t>(readyTileTarget);
        if (needsFlushBeforeWait) {
            if (!TryFlushFullMeshBatches(common, pending)) {
                return;
            }
        }
        WaitUntilGmFlagEquals(ready, static_cast<int32_t>(readyTileTarget));
        FullMeshMGroupSends sends{};
        rows.start += mGroupRowOffset;
        if (rows.count != 0U &&
            !TryStageFullMeshMGroup(common, params, info, rows, lanesPerPeer, destinationRank, rowSequence, sends)) {
            return;
        }
        if (!TryFinishFullMeshMGroup(common, pending, consumed, sends)) {
            return;
        }
    }
    if (rowSequence != 0U) {
        DrainCombineRowBuffers(rowSequence, pending.rowConfig.rowBufferCount);
        PipeNotify<PIPE_MTE2, PIPE_S>(0);
        PipeWait<PIPE_MTE2, PIPE_S>(0);
    }
}

} // namespace MegaMoeImpl::GmmKernel
#endif

#endif
