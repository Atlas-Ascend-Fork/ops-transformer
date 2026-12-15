/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include <type_traits>
#include "../arch35/utils/chunk_gated_delta_rule_vector_utils.h"
#include "utils/chunk_gated_delta_rule_context_arch92.h"
#include "utils/chunk_gated_delta_rule_peer.h"
#include "utils/chunk_gated_delta_rule_sync_arch92.h"
#include "vf/chunk_gated_delta_rule_stage1_vf_arch92.h"
#include "vf/chunk_gated_delta_rule_stage2_vf_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {
using namespace AscendC;
using ChunkGatedDeltaRule::CastFp32ToCompactZnBf16VF;
using ChunkGatedDeltaRule::CopyCompactNzUbToL1;
using ChunkGatedDeltaRule::CopyRowsGmToUb;
using ChunkGatedDeltaRule::CopyRowsUbToGm;
using ChunkGatedDeltaRule::CopyScalarsGmToUb;
using ChunkGatedDeltaRule::RowMajorFp32ToCompactZnBf16VF;
using ChunkGatedDeltaRule::UbAddress;

// Unpaired: one Vec owns all token rows. Paired: each Vec prepares 32 key
// token rows, one diagonal inverse, and all 64 tokens of its own Dv64 state.
// Stage ownership is V -> MTE3 -> V, independently of Cube ProductReady/Free.
// Mutex is the SDK hardware get_buf/rls_buf primitive, NOT a counted HardEvent
// queue. Pair every Lock with Unlock; never seed extra Stage/INPUT "credits".
template <typename stateType, bool hasGamma>
class VectorCompute : private VectorLayout {
    static constexpr bool STATE_FP32 = std::is_same_v<stateType, float>;
    // INPUT protects Q/K/V; GATE protects the GM-to-UB sources of the two Gathers.
    static constexpr MutexID INPUT = 0, STATE = 1, STAGE_BASE = 2, PUB_BASE = 4, SCALAR = 6, GATE = 7;
    static_assert(std::is_same_v<stateType, float> || std::is_same_v<stateType, bfloat16_t>,
                  "A6 v1 supports only FP32 or BF16 state");
    static_assert(STAGE_BASE + 1 < PUB_BASE && PUB_BASE + 1 < SCALAR && SCALAR < GATE && GATE < MUTEX_COUNT,
                  "QKV, state, Stages, publications, scalar indices and raw gates need distinct local resources");
    struct Buffers {
        LocalTensor<float> state, lower, inverse, beta, expG;
        LocalTensor<bfloat16_t> q, k, v, staging;
    };
    struct Prefix {
        uint32_t slot;
        LocalTensor<float> g;
        LocalTensor<bfloat16_t> transforms, rawKcd, vBeta, qPrime, kg, inverse, p;
    };

public:
    __aicore__ explicit inline VectorCompute(const KernelContext<stateType>& context)
        : context_(context)
    {}

    __aicore__ inline void Run(const WorkItem& task)
    {
        const auto b = Bind();
        const uint64_t n = ChunkNum(task.seqLength);
        // Zero this task's physical state, then copy only [valueCount,Dk]. BF16
        // staging is zeroed too, so the active Cast cannot load stale NaN.
        LoadInitialState(task, b);
        if (n == 0) {
            // Cube sends no chunk flags for an empty sequence. Never call Prepare(0).
            StoreFinalState(task, b);
            return;
        }
        InitGatherIndices(task);
        PrepareFirstChunk(task, b);
        for (uint64_t j = 0; j < n; ++j) {
            // No state dependency: start next prefix BEFORE waiting for current Z.
            if (j + 1 < n) {
                Prepare(task, j + 1, b);
            }
            if (!context_.hardwarePaired) {
                WaitForCube<CubeToVectorEvent::ResidualReady>();
            }
            WaitForCube<CubeToVectorEvent::StateDeltaReady>();
            WaitForCube<CubeToVectorEvent::StateBufferFree>();
            const auto prefix = BindPrefix(j);
            UpdateAndPublishState(task, prefix, j + 1 < n, b);
            if (context_.valueSlices == PairedConfig::VALUE_SLICES && !context_.hardwarePaired) {
                // State publication must already be enqueued before the IB
                // PIPE_ALL barrier. Do not delay the next Cube's S input just
                // to return the peer GM-slot credit. The Cube's MTE2 notice is
                // still mandatory: PacketConsumed cannot precede its import.
                WaitForCube<CubeToVectorEvent::PeerPacketReadDone>();
                PairedSync peer(context_.peerWorkspace, context_.params.aiCoreNum, context_.PairedGroup(task));
                peer.Publish(PeerEvent::PacketConsumed, prefix.slot);
            }
        }
        DrainPeerEvents(task, n);
        Mutex::Unlock<PIPE_V>(SCALAR);
    }

private:
    __aicore__ inline void InitGatherIndices(const WorkItem& task)
    {
        auto gather = BufferViews::Ub<uint32_t>(GATHER);
        Mutex::Lock<PIPE_S>(SCALAR);
        if (UseBulkGateInputs()) {
            auto gIndices = BufferViews::Ub<uint32_t>(BULK_GATHER_G);
            auto betaIndices = BufferViews::Ub<uint32_t>(BULK_GATHER_BETA);
            const uint32_t head = static_cast<uint32_t>(task.valueHead);
            for (uint32_t i = 0; i < CHUNK; ++i) {
                // Gather offsets are BYTES. FP32 g and BF16 beta need
                // different tables even though their logical [token,head]
                // positions are identical. Initialize once per head task.
                gIndices.SetValue(i, (i * context_.params.nv + head) * sizeof(float));
                betaIndices.SetValue(i, (i * context_.params.nv + head) * sizeof(bfloat16_t));
            }
        } else {
            for (uint32_t i = 0; i < CHUNK; ++i) {
                gather.SetValue(i, i * BLOCK_SIZE);
            }
        }
        Mutex::Unlock<PIPE_S>(SCALAR);
        Mutex::Lock<PIPE_V>(SCALAR);
    }

    __aicore__ inline void PrepareFirstChunk(const WorkItem& task, const Buffers& b)
    {
        // Issue gates first so their Gather can start while MTE2 finishes Q/K/V.
        StartGatePrefetch(task, 0);
        Mutex::Lock<PIPE_V>(INPUT);
        StartQkvPrefetch(task, 0, b);
        Prepare(task, 0, b);
        // Stage0 generation 1: consume four-input source completion before
        // replacing its active prefix with the initial S0 publication (generation 2).
        PublishState(0, b);
    }

    __aicore__ inline void UpdateAndPublishState(const WorkItem& task, const Prefix& p, bool hasNext, const Buffers& b)
    {
        const uint32_t slot = p.slot;
        const MutexID stage = static_cast<MutexID>(STAGE_BASE + slot);
        // Consume Stage0's generation-2 S0 completion for j=0. Other chunks
        // consume their four-input publication. No old completion may survive
        // until Prepare(j+2), which must acquire generation-3/new-S ownership.
        Mutex::Lock<PIPE_V>(stage);
        UpdateState(p, hasNext, b);
        if (hasNext) {
            // Stage stays V-owned until S conversion finishes, then returns after MTE3.
            if constexpr (!STATE_FP32) {
                PublishPreparedStateLocked(slot);
            } else {
                PublishStateLocked(slot, b);
            }
            // Free only AFTER MTE3 has read Stage as S, not merely after V consumed product.
            NotifyCube<PIPE_MTE3, VectorToCubeEvent::StateDeltaBufferFree>();
        } else {
            // Last chunk has NO Stage -> MTE3 S publication. Release the
            // hardware V owner only; do not manufacture a Stage DMA/fence.
            Mutex::Unlock<PIPE_V>(stage);
            StoreFinalState(task, b);
            // The only consumer is Cube's final ProductFree drain.
            NotifyCube<PIPE_MTE3, VectorToCubeEvent::StateDeltaBufferFree>();
        }
    }

    __aicore__ inline void UpdateState(const Prefix& p, bool hasNext, const Buffers& b)
    {
        // Prepare(j+1) used the OTHER G slot. This G64 still belongs to j,
        // even though the single expG/beta/input buffers now hold j+1.
        auto g = p.g;
        if constexpr (!STATE_FP32) {
            // Both Dv paths retain BF16 delta in the separate receive area.
            // Only the physical row count differs; keep update/rounding/NZ
            // publication in one shared VF rather than a paired-only fast path.
            auto stateNz = p.transforms;
            if (context_.valueTileRows == HALF_VALUE_DIM) {
                if (hasNext) {
                    AscendC::VF_CALL<UpdateBf16DeltaStateVF<HALF_VALUE_DIM, true>>(
                        UbAddress(b.state), UbAddress(b.staging), UbAddress(stateNz), UbAddress(g) + CHUNK - 1);
                } else {
                    // finalState remains row-major through the original
                    // StoreFinalState conversion; no unused NZ is written.
                    AscendC::VF_CALL<UpdateBf16DeltaStateVF<HALF_VALUE_DIM, false>>(
                        UbAddress(b.state), UbAddress(b.staging), UbAddress(stateNz), UbAddress(g) + CHUNK - 1);
                }
            } else {
                if (hasNext) {
                    AscendC::VF_CALL<UpdateBf16DeltaStateVF<DIM, true>>(UbAddress(b.state), UbAddress(b.staging),
                                                                        UbAddress(stateNz), UbAddress(g) + CHUNK - 1);
                } else {
                    AscendC::VF_CALL<UpdateBf16DeltaStateVF<DIM, false>>(UbAddress(b.state), UbAddress(b.staging),
                                                                         UbAddress(stateNz), UbAddress(g) + CHUNK - 1);
                }
            }
        } else {
            // FP32 delta aliases the future NZ output in Stage: finish the
            // complete update before a separate state-publication pass.
            const uint32_t stateElements = context_.valueTileRows * DIM;
            auto product = BufferViews::Ub<float>(PrefixTransformsUbOffset(p.slot));
            AscendC::VF_CALL<UpdateFp32StateByExpVF>(UbAddress(b.state), UbAddress(product), UbAddress(g) + CHUNK - 1,
                                                     stateElements);
        }
    }

    __aicore__ inline void DrainPeerEvents(const WorkItem& task, uint64_t n)
    {
        if (context_.hardwarePaired) {
            // Prepare(j+1) consumed notice j before its hardware phase. The
            // last chunk has no next Prepare, so drain its single local notice.
            // No last-slot GM reuse or software ACK needs a tail rendezvous.
            WaitForCube<CubeToVectorEvent::PeerPacketReadDone>();
        } else if (context_.valueSlices == PairedConfig::VALUE_SLICES) {
            PairedSync peer(context_.peerWorkspace, context_.params.aiCoreNum, context_.PairedGroup(task));
            // Earlier generations were consumed before Prepare(j+2). Drain
            // the final occupied generation of each binary software-event slot.
            const uint64_t first = n > PairedConfig::SLOTS ? n - PairedConfig::SLOTS : 0;
            for (uint64_t j = first; j < n; ++j) {
                peer.Wait(PeerEvent::PacketConsumed, j % PairedConfig::SLOTS);
            }
        }
    }

    __aicore__ inline bool UseBulkGateInputs() const
    {
        // ValueSlicesForLaunch permits two slices only for Dk=Dv=128.
        // Keep other head counts and all unpaired shapes on the legacy path.
        return context_.valueSlices == PairedConfig::VALUE_SLICES && context_.params.nv == BULK_GATE_HEADS;
    }
    __aicore__ inline Buffers Bind()
    {
        return {BufferViews::Ub<float>(STATE_OFFSET),
                BufferViews::Ub<float>(LOWER_OFFSET),
                BufferViews::Ub<float>(INVERSE_WORK_OFFSET),
                BufferViews::Ub<float>(BETA_FP32),
                BufferViews::Ub<float>(EXP_G),
                BufferViews::Ub<bfloat16_t>(Q_OFFSET),
                BufferViews::Ub<bfloat16_t>(K_OFFSET),
                BufferViews::Ub<bfloat16_t>(V_OFFSET),
                BufferViews::Ub<bfloat16_t>(UB_STATE_DELTA_BF16_OFFSET)};
    }
    __aicore__ inline Prefix BindPrefix(uint64_t j)
    {
        const uint32_t s = j % PairedConfig::SLOTS;
        auto t = BufferViews::Ub<bfloat16_t>(PrefixTransformsUbOffset(s));
        return {s,
                BufferViews::Ub<float>(s == 0 ? G0 : G1),
                t,
                t,
                t[MATRIX_ELEMS],
                t[2 * MATRIX_ELEMS],
                t[3 * MATRIX_ELEMS],
                BufferViews::Ub<bfloat16_t>(INVERSE_PUBLISH_OFFSET + s * SCORE_SLICE_ELEMS * sizeof(bfloat16_t)),
                BufferViews::Ub<bfloat16_t>(P_PUBLISH_OFFSET + s * SCORE_SLICE_ELEMS * sizeof(bfloat16_t))};
    }
    __aicore__ inline void LoadInitialState(const WorkItem& task, const Buffers& b)
    {
        const uint32_t stateElements = context_.valueTileRows * DIM;
        Mutex::Lock<PIPE_V>(STATE);
        Duplicate(b.state, 0.0f, stateElements);
        if constexpr (!STATE_FP32) {
            Duplicate(b.staging, static_cast<bfloat16_t>(0), stateElements);
        }
        Mutex::Unlock<PIPE_V>(STATE);
        Mutex::Lock<PIPE_MTE2>(STATE);
        const auto offset = context_.InitialStateOffset(task.batchId, task.valueHead, task.valueBegin);
        if constexpr (STATE_FP32) {
            CopyRowsGmToUb<DIM>(b.state, context_.params.initialState[offset], task.valueCount, context_.params.dk,
                                context_.params.dk);
        } else {
            CopyRowsGmToUb<DIM>(b.staging, context_.params.initialState[offset], task.valueCount, context_.params.dk,
                                context_.params.dk);
        }
        Mutex::Unlock<PIPE_MTE2>(STATE);
        Mutex::Lock<PIPE_V>(STATE);
        if constexpr (!STATE_FP32) {
            Cast(b.state, b.staging, RoundMode::CAST_NONE, stateElements);
        }
        // Retain STATE's V ownership until final output MTE3; preparation never changes main S.
    }
    __aicore__ inline void StoreFinalState(const WorkItem& task, const Buffers& b)
    {
        const uint32_t stateElements = context_.valueTileRows * DIM;
        if constexpr (!STATE_FP32) {
            // GM interface is row-major, not the NZ copy sent to L1.
            Cast(b.staging, b.state, RoundMode::CAST_RINT, stateElements);
        }
        Mutex::Unlock<PIPE_V>(STATE);
        Mutex::Lock<PIPE_MTE3>(STATE);
        const auto offset = context_.FinalStateOffset(task.batchId, task.valueHead, task.valueBegin);
        if constexpr (STATE_FP32) {
            CopyRowsUbToGm<DIM>(context_.params.finalState[offset], b.state, task.valueCount, context_.params.dk,
                                context_.params.dk);
        } else {
            CopyRowsUbToGm<DIM>(context_.params.finalState[offset], b.staging, task.valueCount, context_.params.dk,
                                context_.params.dk);
        }
        // The next task takes STATE on V before clearing state/staging, including after an empty sequence.
        Mutex::Unlock<PIPE_MTE3>(STATE);
    }
    __aicore__ inline void PublishState(uint32_t slot, const Buffers& b)
    {
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(STAGE_BASE + slot));
        PublishStateLocked(slot, b);
    }
    __aicore__ inline void PublishStateLocked(uint32_t slot, const Buffers& b)
    {
        auto nz = BufferViews::Ub<bfloat16_t>(PrefixTransformsUbOffset(slot));
        // All padded state cells stay zero; split tasks publish only [64,128].
        AscendC::VF_CALL<RowMajorFp32ToCompactZnBf16VF>(
            UbAddress(b.state), UbAddress(nz), static_cast<uint16_t>(context_.valueTileRows),
            static_cast<uint16_t>(DIM), static_cast<uint16_t>(DIM), static_cast<uint16_t>(context_.valueTileRows));
        PublishPreparedStateLocked(slot);
    }
    // Caller owns Stage on V and has completed its BF16 compact-NZ output.
    // Keep the original V -> MTE3 ownership and notification point for both
    // the legacy conversion and the fused BF16-delta state path.
    __aicore__ inline void PublishPreparedStateLocked(uint32_t slot)
    {
        const MutexID stage = static_cast<MutexID>(STAGE_BASE + slot);
        auto nz = BufferViews::Ub<bfloat16_t>(PrefixTransformsUbOffset(slot));
        Mutex::Unlock<PIPE_V>(stage);
        Mutex::Lock<PIPE_MTE3>(stage);
        if (context_.valueTileRows == HALF_VALUE_DIM) {
            CopyCompactNzUbToL1<HALF_VALUE_DIM, DIM, HALF_VALUE_DIM>(nz, BufferViews::L1<bfloat16_t>(L1_STATE_OFFSET),
                                                                     0);
        } else {
            CopyCompactNzUbToL1<DIM, DIM, DIM>(nz, BufferViews::L1<bfloat16_t>(L1_STATE_OFFSET), 0);
        }
        NotifyCube<PIPE_MTE3, VectorToCubeEvent::StateReady>();
        Mutex::Unlock<PIPE_MTE3>(stage);
    }
    // Caller owns the Q/K/V buffers on V, including any tail clear below.
    __aicore__ inline void StartQkvPrefetch(const WorkItem& task, uint64_t j, const Buffers& b)
    {
        const uint32_t rows = ChunkValidRows(task.seqLength, j);
        const uint64_t token = task.tokenStart + j * CHUNK;
        const bool paired = context_.valueSlices == PairedConfig::VALUE_SLICES;
        const uint32_t rowBegin = paired ? task.valueBegin / 2 : 0;
        const uint32_t keyRows =
            paired ? (rows <= rowBegin ? 0 : (rows - rowBegin < HALF_CHUNK ? rows - rowBegin : HALF_CHUNK)) : rows;
        const uint64_t qk = (token + rowBegin) * context_.params.nk * context_.params.dk +
                            context_.QueryKeyHead(task.valueHead) * context_.params.dk;
        const uint64_t v =
            token * context_.params.nv * context_.params.dv + task.valueHead * context_.params.dv + task.valueBegin;
        // Paired Q/K clears and copies touch only the low 32 rows. The high
        // halves may already hold a different chunk's bulk g/beta.
        // Every consumed cell is overwritten for full D128 or Dv-sliced tiles.
        // The unused upper 64 value columns of a split task are never read.
        // Tail rows or padded logical features still need the original clear.
        const bool fullInputTile =
            rows == CHUNK && context_.params.dk == DIM && task.valueCount == context_.valueTileRows;
        if (paired) {
            if (keyRows != HALF_CHUNK) {
                Duplicate(b.q, static_cast<bfloat16_t>(0), HALF_CHUNK * DIM);
                Duplicate(b.k, static_cast<bfloat16_t>(0), HALF_CHUNK * DIM);
            }
            if (rows != CHUNK) {
                // Only the low 64 features are consumed; clearing the full
                // physical rows also makes every tail load deterministic.
                Duplicate(b.v, static_cast<bfloat16_t>(0), MATRIX_ELEMS);
            }
        } else if (!fullInputTile) {
            Duplicate(b.q, static_cast<bfloat16_t>(0), 3 * MATRIX_ELEMS);
        }
        Mutex::Unlock<PIPE_V>(INPUT);
        Mutex::Lock<PIPE_MTE2>(INPUT);
        // An upper-half tail may contain no Q/K rows. Never issue a zero-block
        // DMA or dereference its logically out-of-sequence GM row.
        if (keyRows != 0) {
            CopyRowsGmToUb<DIM>(b.q, context_.params.query[qk], keyRows, context_.params.dk,
                                context_.params.nk * context_.params.dk);
            CopyRowsGmToUb<DIM>(b.k, context_.params.key[qk], keyRows, context_.params.dk,
                                context_.params.nk * context_.params.dk);
        }
        CopyRowsGmToUb<DIM>(b.v, context_.params.value[v], rows, task.valueCount,
                            context_.params.nv * context_.params.dv);
        Mutex::Unlock<PIPE_MTE2>(INPUT);
    }

    __aicore__ inline void StartGatePrefetch(const WorkItem& task, uint64_t j)
    {
        const uint32_t rows = ChunkValidRows(task.seqLength, j);
        const uint64_t token = task.tokenStart + j * CHUNK;
        Mutex::Lock<PIPE_MTE2>(GATE);
        if (UseBulkGateInputs()) {
            // One contiguous transfer per tensor, from this CHUNK's first
            // token and head0, not the local 32-token Q/K rowBegin. Copy only
            // valid rows: a 44-token tail never reads the next batch/GM end.
            const uint32_t gateElements = rows * context_.params.nv;
            if constexpr (hasGamma) {
                CopyRowsGmToUb<CHUNK * BULK_GATE_HEADS>(BufferViews::Ub<float>(BULK_G_OFFSET),
                                                        context_.params.g[token * context_.params.nv], 1, gateElements,
                                                        gateElements);
            }
            CopyRowsGmToUb<CHUNK * BULK_GATE_HEADS>(BufferViews::Ub<bfloat16_t>(BULK_BETA_OFFSET),
                                                    context_.params.beta[token * context_.params.nv], 1, gateElements,
                                                    gateElements);
        } else {
            if constexpr (hasGamma) {
                CopyScalarsGmToUb(BufferViews::Ub<float>(RAW_G),
                                  context_.params.g[token * context_.params.nv + task.valueHead], rows,
                                  context_.params.nv);
            }
            CopyScalarsGmToUb(BufferViews::Ub<bfloat16_t>(RAW_BETA),
                              context_.params.beta[token * context_.params.nv + task.valueHead], rows,
                              context_.params.nv);
        }
        Mutex::Unlock<PIPE_MTE2>(GATE);
    }

    // The Stage1 input VFs are the last readers of this chunk's Q/K/V.
    __aicore__ inline void ReleaseInputOrPrefetchNext(const WorkItem& task, uint64_t j, const Buffers& b)
    {
        if (j + 1 < ChunkNum(task.seqLength)) {
            StartQkvPrefetch(task, j + 1, b);
        } else {
            Mutex::Unlock<PIPE_V>(INPUT);
        }
    }

    __aicore__ inline void PrepareScalars(const WorkItem& task, uint64_t j, const Buffers& b, const Prefix& p)
    {
        const uint32_t rows = ChunkValidRows(task.seqLength, j);
        Mutex::Lock<PIPE_V>(GATE);
        auto compactBeta = BufferViews::Ub<bfloat16_t>(BETA_COMPACT);
        auto indices = BufferViews::Ub<uint32_t>(GATHER);
        Duplicate(p.g, 0.0f, CHUNK);
        Duplicate(compactBeta, static_cast<bfloat16_t>(0), CHUNK);
        if constexpr (!hasGamma) {
            Duplicate(b.expG, 1.0f, CHUNK);
        }
        if (UseBulkGateInputs()) {
            if constexpr (hasGamma) {
                Gather(p.g, BufferViews::Ub<float>(BULK_G_OFFSET), BufferViews::Ub<uint32_t>(BULK_GATHER_G),
                       static_cast<uint32_t>(0), rows);
            }
            Gather(compactBeta, BufferViews::Ub<bfloat16_t>(BULK_BETA_OFFSET),
                   BufferViews::Ub<uint32_t>(BULK_GATHER_BETA), static_cast<uint32_t>(0), rows);
        } else {
            if constexpr (hasGamma) {
                Gather(p.g, BufferViews::Ub<float>(RAW_G), indices, static_cast<uint32_t>(0), rows);
            }
            Gather(compactBeta, BufferViews::Ub<bfloat16_t>(RAW_BETA), indices, static_cast<uint32_t>(0), rows);
        }
        // The current VF reads compactBeta and p.g. MTE2 can now overwrite
        // only the raw Gather sources while those compact values are in use.
        Mutex::Unlock<PIPE_V>(GATE);
        if (j + 1 < ChunkNum(task.seqLength)) {
            StartGatePrefetch(task, j + 1);
        }
        // One producer for beta FP32, cumulative G, exp(G) and the 64 Kg
        // coefficients. Keep this common to both Gather layouts and Dv paths.
        AscendC::VF_CALL<PrepareGateScalarsVF<hasGamma>>(UbAddress(compactBeta), UbAddress(b.beta), UbAddress(p.g),
                                                         UbAddress(b.expG),
                                                         UbAddress(BufferViews::Ub<float>(KG_DECAY)));
    }
    __aicore__ inline void Prepare(const WorkItem& task, uint64_t j, const Buffers& b)
    {
        if (context_.valueSlices == PairedConfig::VALUE_SLICES) {
            PreparePaired(task, j, b);
            return;
        }
        const auto p = BindPrefix(j);
        WaitForCube<CubeToVectorEvent::ChunkSlotFree>(p.slot);
        const MutexID stage = static_cast<MutexID>(STAGE_BASE + p.slot);
        const MutexID pub = static_cast<MutexID>(PUB_BASE + p.slot);
        Mutex::Lock<PIPE_V>(stage);
        // Acquire publication batch BEFORE P is constructed, not only before inverse pack.
        Mutex::Lock<PIPE_V>(pub);
        PrepareScalars(task, j, b, p);
        // DMA/Gather used only validRows, but the VF processes the complete
        // physical 64-row tile. Prefetch and scalar preparation zeroed its tail.
        constexpr uint16_t physicalRows = static_cast<uint16_t>(CHUNK);
        const bool fullDim = context_.params.dk == DIM && task.valueCount == DIM;
        // Paired tasks returned above: this path always has physical Dv=128.
        // Only the full-D128 VF overwrites all four matrices without padding.
        if (!fullDim) {
            Duplicate(p.transforms, static_cast<bfloat16_t>(0), 4 * MATRIX_ELEMS);
        }
        Mutex::Lock<PIPE_V>(INPUT);
        if (fullDim) {
            AscendC::VF_CALL<PrepareStage1FullDimSliceVF>(
                UbAddress(b.q), UbAddress(b.k), UbAddress(b.v), UbAddress(p.rawKcd), UbAddress(p.vBeta),
                UbAddress(p.qPrime), UbAddress(p.kg), UbAddress(b.beta), UbAddress(p.g), UbAddress(b.expG),
                UbAddress(BufferViews::Ub<float>(KG_DECAY)), context_.params.scale, static_cast<uint16_t>(0),
                physicalRows, static_cast<uint16_t>(DIM), static_cast<uint16_t>(0), static_cast<uint16_t>(CHUNK));
        } else {
            AscendC::VF_CALL<PrepareStage1SliceVF>(
                UbAddress(b.q), UbAddress(b.k), UbAddress(b.v), UbAddress(p.rawKcd), UbAddress(p.vBeta),
                UbAddress(p.qPrime), UbAddress(p.kg), UbAddress(b.beta), UbAddress(p.g), UbAddress(b.expG),
                UbAddress(BufferViews::Ub<float>(KG_DECAY)), context_.params.scale, static_cast<uint16_t>(0),
                physicalRows, static_cast<uint16_t>(context_.params.dk), static_cast<uint16_t>(task.valueCount),
                static_cast<uint16_t>(DIM), static_cast<uint16_t>(DIM), static_cast<uint16_t>(0),
                static_cast<uint16_t>(CHUNK));
        }
        // Q/K/V have no consumers after Stage1. Reuse their single buffer for
        // next-chunk DMA while current L/P construction and diagonal inverses run.
        // Defer the next Gather/Cast/Cumsum: current L/P still reads b.beta.
        ReleaseInputOrPrefetchNext(task, j, b);
        Mutex::Unlock<PIPE_V>(stage);
        Mutex::Lock<PIPE_MTE3>(stage);
        const uint32_t base = p.slot * L1_SLOT_STRIDE_BYTES;
        // Unsplit rawKcd/vBeta are adjacent full [64,128] NZ matrices.
        CopyCompactNzUbToL1<CHUNK, DIM, CHUNK, 2>(p.rawKcd, BufferViews::L1<bfloat16_t>(base + L1_RAW_KCD_OFFSET), 0);
        CopyCompactNzUbToL1<CHUNK, DIM, DIM>(p.qPrime, BufferViews::L1<bfloat16_t>(base + L1_KCD_QPRIME_OFFSET), CHUNK);
        CopyCompactNzUbToL1<CHUNK, DIM, CHUNK>(p.kg, BufferViews::L1<bfloat16_t>(base + L1_KG_OFFSET), 0);
        Mutex::Unlock<PIPE_MTE3>(stage);
        WaitForCube<CubeToVectorEvent::PrefixScoresReady>(p.slot);
        auto gram = BufferViews::Ub<bfloat16_t>(PrefixDirectOffset(p.slot));
        AscendC::VF_CALL<BuildLowerAndMaskedQktExactSliceVF>(
            UbAddress(b.lower), UbAddress(b.inverse), UbAddress(p.p), UbAddress(gram),
            UbAddress(gram) + SCORE_SLICE_ELEMS, UbAddress(p.g), UbAddress(b.beta), context_.params.scale,
            static_cast<uint16_t>(0), static_cast<uint16_t>(CHUNK), static_cast<uint16_t>(CHUNK));
        // These are two mathematical diagonal blocks, not two AIV slices.
        // Both calls receive the same complete [64,64] bases. A11 must leave
        // inverse[32:64,0:32] == -L10 untouched for Cube MMAD 2/3.
        InverseDiagonalBlock32(b.lower, b.inverse, 0, CHUNK);
        InverseDiagonalBlock32(b.lower, b.inverse, HALF_CHUNK, CHUNK);
        AscendC::VF_CALL<CastFp32ToCompactZnBf16VF>(UbAddress(b.inverse), UbAddress(p.inverse),
                                                    static_cast<uint16_t>(CHUNK), static_cast<uint16_t>(CHUNK));
        NotifyCube<PIPE_V, VectorToCubeEvent::PrefixScoresBufferFree>(p.slot);
        Mutex::Unlock<PIPE_V>(pub);
        Mutex::Lock<PIPE_MTE3>(pub);
        CopyCompactNzUbToL1<CHUNK, CHUNK, CHUNK>(p.inverse, BufferViews::L1<bfloat16_t>(base + L1_INVERSE_OFFSET), 0);
        NotifyCube<PIPE_MTE3, VectorToCubeEvent::InverseInputsReady>(p.slot);
        CopyCompactNzUbToL1<CHUNK, CHUNK, CHUNK>(p.p, BufferViews::L1<bfloat16_t>(base + L1_MASKED_QKT_OFFSET), 0);
        NotifyCube<PIPE_MTE3, VectorToCubeEvent::CausalScoresReady>(p.slot);
        Mutex::Unlock<PIPE_MTE3>(pub);
    }

    __aicore__ inline void PreparePaired(const WorkItem& task, uint64_t j, const Buffers& b)
    {
        const auto p = BindPrefix(j);
        const uint32_t group = context_.PairedGroup(task);
        const uint32_t rowBegin = task.valueBegin / 2;
        PairedWorkspace workspace(context_.peerWorkspace, context_.params.aiCoreNum);
        PairedSync peer(context_.peerWorkspace, context_.params.aiCoreNum, group);
        WaitForCube<CubeToVectorEvent::ChunkSlotFree>(p.slot);
        if (j >= PairedConfig::SLOTS && !context_.hardwarePaired) {
            peer.Wait(PeerEvent::PacketConsumed, p.slot);
        }
        const MutexID stage = static_cast<MutexID>(STAGE_BASE + p.slot);
        const MutexID pub = static_cast<MutexID>(PUB_BASE + p.slot);
        Mutex::Lock<PIPE_V>(stage);
        Mutex::Lock<PIPE_V>(pub);
        PrepareScalars(task, j, b, p);
        Mutex::Lock<PIPE_V>(INPUT);
        AscendC::VF_CALL<PreparePairedKeyInputsVF>(
            UbAddress(b.q), UbAddress(b.k), UbAddress(p.rawKcd), UbAddress(p.qPrime), UbAddress(p.kg),
            UbAddress(b.beta), UbAddress(p.g), UbAddress(b.expG), UbAddress(BufferViews::Ub<float>(KG_DECAY)),
            context_.params.scale, static_cast<uint16_t>(rowBegin));
        AscendC::VF_CALL<PreparePairedValueInputVF>(UbAddress(b.v), UbAddress(p.vBeta), UbAddress(b.beta));

        if (context_.hardwarePaired) {
            // Both input VFs have finished reading raw Q/K/V. Enqueue the next
            // raw DMA before this chunk's Stage publication and Gram wait.
            // Stage/PUB and the current compact beta/expG/G do not alias INPUT.
            // Do not move the next PrepareScalars: current L/P still needs beta/G.
            ReleaseInputOrPrefetchNext(task, j, b);
        }

        auto packet = workspace.Packet(group, p.slot);
        const uint32_t base = p.slot * L1_SLOT_STRIDE_BYTES;
        Mutex::Unlock<PIPE_V>(stage);
        Mutex::Lock<PIPE_MTE3>(stage);
        CopyCompactNzUbToL1<HALF_CHUNK, DIM, CHUNK>(p.rawKcd, BufferViews::L1<bfloat16_t>(base + L1_RAW_KCD_OFFSET),
                                                    rowBegin);
        CopyCompactNzUbToL1<CHUNK, HALF_VALUE_DIM, CHUNK>(p.vBeta, BufferViews::L1<bfloat16_t>(base + L1_VBETA_OFFSET),
                                                          0);
        CopyCompactNzUbToL1<HALF_CHUNK, DIM, DIM>(p.qPrime, BufferViews::L1<bfloat16_t>(base + L1_KCD_QPRIME_OFFSET),
                                                  CHUNK + rowBegin);
        CopyCompactNzUbToL1<HALF_CHUNK, DIM, CHUNK>(p.kg, BufferViews::L1<bfloat16_t>(base + L1_KG_OFFSET), rowBegin);
        DataCopy(packet[PairedWorkspace::RAW], p.rawKcd, HALF_CHUNK * DIM);
        DataCopy(packet[PairedWorkspace::QPRIME], p.qPrime, HALF_CHUNK * DIM);
        DataCopy(packet[PairedWorkspace::KG], p.kg, HALF_CHUNK * DIM);
        Mutex::Unlock<PIPE_MTE3>(stage);

        auto gram = BufferViews::Ub<bfloat16_t>(PrefixDirectOffset(p.slot));
        // Both Cubes produce their own full Gram. Select this group's token
        // rows locally; no GM Gram round-trip or Gram software event remains.
        WaitForCube<CubeToVectorEvent::PrefixScoresReady>(p.slot);
        if (!context_.hardwarePaired) {
            // Keep the original scheduling for the software peer-event path.
            ReleaseInputOrPrefetchNext(task, j, b);
        }
        const uint32_t rowOffset = rowBegin * CHUNK;
        const uint32_t qktOffset = SCORE_SLICE_ELEMS + rowOffset;
        AscendC::VF_CALL<BuildLowerAndMaskedQktExactSliceVF>(
            UbAddress(b.lower) + rowOffset, UbAddress(b.inverse) + rowOffset, UbAddress(p.p),
            UbAddress(gram) + rowOffset, UbAddress(gram) + qktOffset, UbAddress(p.g), UbAddress(b.beta) + rowBegin,
            context_.params.scale, static_cast<uint16_t>(rowBegin), static_cast<uint16_t>(HALF_CHUNK),
            static_cast<uint16_t>(CHUNK));
        InverseDiagonalBlock32(b.lower, b.inverse, rowBegin, CHUNK);
        AscendC::VF_CALL<CastFp32ToCompactZnBf16VF>(UbAddress(b.inverse) + rowOffset, UbAddress(p.inverse),
                                                    static_cast<uint16_t>(HALF_CHUNK), static_cast<uint16_t>(CHUNK));
        NotifyCube<PIPE_V, VectorToCubeEvent::PrefixScoresBufferFree>(p.slot);
        Mutex::Unlock<PIPE_V>(pub);
        Mutex::Lock<PIPE_MTE3>(pub);
        CopyCompactNzUbToL1<HALF_CHUNK, CHUNK, CHUNK>(p.inverse, BufferViews::L1<bfloat16_t>(base + L1_INVERSE_OFFSET),
                                                      rowBegin);
        CopyCompactNzUbToL1<HALF_CHUNK, CHUNK, CHUNK>(p.p, BufferViews::L1<bfloat16_t>(base + L1_MASKED_QKT_OFFSET),
                                                      rowBegin);
        DataCopy(packet[PairedWorkspace::P], p.p, HALF_CHUNK * CHUNK);
        DataCopy(packet[PairedWorkspace::INVERSE], p.inverse, HALF_CHUNK * CHUNK);
        Mutex::Unlock<PIPE_MTE3>(pub);
        if (context_.hardwarePaired) {
            // R_j merges two facts: every packet j has finished MTE3, and
            // (j>0) every Cube has read its peer's packet j-1. Import(j-1)
            // precedes the Cube's state wait, so this lookahead cannot wait
            // for a future S. R_j makes slot (j-1)&1 reusable in Prepare(j+1).
            // Initial R_0 has no old packet; local L1/UB ownership stays intact.
            if (j != 0) {
                WaitForCube<CubeToVectorEvent::PeerPacketReadDone>();
            }
            PublishPairedHardwarePhase();
        } else {
            // General P3 fallback: pairwise GM events permit unequal lengths.
            peer.Publish(PeerEvent::PacketReady, p.slot);
            peer.Wait(PeerEvent::PacketReady, p.slot);
        }
        NotifyCube<PIPE_MTE3, VectorToCubeEvent::InverseInputsReady>(p.slot);
        NotifyCube<PIPE_MTE3, VectorToCubeEvent::CausalScoresReady>(p.slot);
    }
    const KernelContext<stateType>& context_;
};
} // namespace ChunkGatedDeltaRuleArch92
