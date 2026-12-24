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
 * \file text_gated_residual_grad_kernel_common.h
 * \brief Shared TextGatedResidualGrad initialization and Cube/Vector execution.
 */
#ifndef TEXT_GATED_RESIDUAL_GRAD_KERNEL_COMMON_H
#define TEXT_GATED_RESIDUAL_GRAD_KERNEL_COMMON_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "kernel_operator.h"
#include "text_gated_residual_grad_tiling_data_arch35.h"
#include "text_gated_residual_grad_pipeline_arch35.h"
#include "text_gated_residual_grad_chunk_state.h"
#include "text_gated_residual_grad_vector_arch35.h"
#include "text_gated_residual_grad_credit_sync.h"
#include "../text_gated_residual_grad_catlass_gemm.h"
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
#include "text_gated_residual_grad_catlass_chunk.h"
#endif

namespace TextGatedResidualGrad {

// Ascend 950 and Atlas A2/A3 share the chunk scheduler. Each entry supplies its Cube backend.
template <typename D_T, int HAS_GAMMA, class GemmT>
class KernelTextGatedResidualGrad {
public:
    __aicore__ inline void Init(GM_ADDR gradMixed, GM_ADDR x, GM_ADDR wDown, GM_ADDR wUp, GM_ADDR invRms,
                                GM_ADDR downPreAct, GM_ADDR up, GM_ADDR gradInject, GM_ADDR wGate, GM_ADDR gamma,
                                GM_ADDR inject, GM_ADDR dx, GM_ADDR dwDown, GM_ADDR dwUp, GM_ADDR dwGate,
                                GM_ADDR dgamma, GM_ADDR workspace,
                                const TextGatedResidualGradTilingDataArch35* tilingData, GradientCoreResource& resource)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            gemm_.resource = &resource;
        }
        InitSchedule(tilingData, workspace);
        gmWUp_ = wUp;
        gmWDown_ = wDown;
        gmWGate_ = wGate;
        InitWorkspaceLayout(tilingData);
        credit_.Init(workspace_, 0U, taskCount_, workspaceSlots_, aicNum_, static_cast<uint32_t>(tilingData->aivNum));
        if ASCEND_IS_AIV {
            vector_.Init(gradMixed, x, wDown, wUp, invRms, downPreAct, up, gradInject, wGate, gamma, inject, dx, dwDown,
                         dwUp, dwGate, dgamma, workspace, layout_, tilingData, resource.ubBuf);
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            if constexpr (HAS_GAMMA) {
                vector_.EnableResidentDgamma();
            }
#endif
        }
    }

    __aicore__ inline void Process()
    {
        // Empty token input still has nonempty weight and gamma gradients to zero.
        if (taskCount_ == 0U) {
            if ASCEND_IS_AIV {
                vector_.ZeroEmptyOutputs();
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            }
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
            AscendC::SyncAll<false>();
#endif
            return;
        }
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if ASCEND_IS_AIV {
            vector_.PrepareWeights();
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#endif
        ProcessChunks();
    }

private:
    CATLASS_DEVICE void InitSchedule(const TextGatedResidualGradTilingDataArch35* tilingData, GM_ADDR workspace)
    {
        taskRows_ = static_cast<uint32_t>(tilingData->taskRows);
        fullBatchRows_ = static_cast<uint32_t>(tilingData->fullBatchRows);
        n_ = static_cast<uint32_t>(tilingData->n);
        c_ = static_cast<uint32_t>(tilingData->c);
        r_ = static_cast<uint32_t>(tilingData->r);
        d_ = static_cast<uint32_t>(tilingData->d);
        taskCount_ = static_cast<uint32_t>(tilingData->taskCount);
        workspaceSlots_ = static_cast<uint32_t>(tilingData->workspaceSlots);
        splitkFactor_ = static_cast<uint32_t>(tilingData->splitkFactor);
        hasGate_ = static_cast<uint32_t>(tilingData->hasGate);
        aicNum_ = static_cast<uint32_t>(tilingData->aicNum);
        xnPanelRows_ = tilingData->xnPanelRows;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        uint32_t cube = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            cube /= HC_GRAD_AIV_PER_AIC;
        }
        ownerRows_ = ChunkC1aRange(::Min(n_, fullBatchRows_), cube, aicNum_);
#endif
        workspace_ = workspace;
    }

    CATLASS_DEVICE void InitWorkspaceLayout(const TextGatedResidualGradTilingDataArch35* tilingData)
    {
        const bool hasChunks = fullBatchRows_ != 0U;
        const uint32_t dxColumns = HcGradDxColumns(c_, r_, hasGate_ != 0U, tilingData->denseDx != 0U);
        layout_ = BuildHcGradWorkspaceLayout(workspaceSlots_, splitkFactor_, static_cast<uint32_t>(tilingData->aivNum),
                                             c_, static_cast<uint32_t>(tilingData->h), r_, d_, sizeof(D_T),
                                             HAS_GAMMA != 0, false, taskRows_, fullBatchRows_, hasChunks, dxColumns,
                                             tilingData->recomputeDirect != 0, tilingData->duplicateV1Operands != 0U,
                                             hasChunks, hasChunks);
        g56Rows_ = layout_.g56Rows;
        gateRows_ = layout_.gateRows;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (tilingData->weightPackOffset != 0U) {
            pack_ = BuildHcGradA2WeightNzLayout(tilingData->weightPackOffset, fullBatchRows_, c_, r_, d_);
        }
#elif HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        projectionTail_ = ReserveA5ProjectionTail(layout_, n_);
#endif
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2 || HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    __aicore__ inline void SetChunkState(uint32_t rowBegin, uint32_t chunk)
    {
        const uint32_t remaining = n_ - rowBegin;
        chunk_.rowBegin = rowBegin;
        chunk_.rows = remaining < fullBatchRows_ ? remaining : fullBatchRows_;
        chunk_.taskCount = (chunk_.rows + taskRows_ - 1U) / taskRows_;
        chunk_.parity = chunk & 1U;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (rowBegin != 0U && chunk_.rows < fullBatchRows_) {
            SelectA2TailBuffers(layout_, pack_, splitkFactor_, chunk_.parity);
            if ASCEND_IS_AIV {
                vector_.SetTailBuffers(layout_, pack_);
            }
        }
#endif
        if ASCEND_IS_AIV {
            vector_.SetChunk(rowBegin, chunk_.rows, chunk_.taskCount, chunk_.parity);
        }
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
    __aicore__ inline void ProduceV1()
    {
        if ASCEND_IS_AIV {
            if (!vector_.TryProcessFullV1()) {
                for (uint32_t task = 0; task < chunk_.taskCount; ++task) {
                    vector_.ProcessV1Task(task);
                }
            }
        }
    }

    __aicore__ inline bool ProduceV3()
    {
        if (!vector_.TryProcessV3FullBatch()) {
            for (uint32_t task = 0; task < chunk_.taskCount; ++task) {
                vector_.ProcessV3Task(task);
            }
            return false;
        }
        return true;
    }

#else
    // V1 can run before V6 completes only with a second operand bank
    // and no shared direct tensor. The single DX slot is released separately.
    __aicore__ inline bool CanOverlapV1() const
    {
        return layout_.duplicateV1Operands && layout_.recomputeDirect && n_ > fullBatchRows_;
    }

    __aicore__ inline bool NeedsUbCredit() const
    {
        return chunk_.rowBegin == 0U || CanOverlapV1();
    }

    __aicore__ inline bool UsePairedDxCredit() const
    {
        // The opening DX must also wait for WConcat from every Vector core.
        return chunk_.rowBegin != 0U;
    }

    __aicore__ inline bool RunG56First() const
    {
        return AscendC::GetBlockIdx() >= aicNum_ / HC_GRAD_A5_WEIGHT_GRADIENTS;
    }

    __aicore__ inline void ProduceV1FeatureSlices()
    {
        if (ownerRows_.start >= chunk_.rows || ownerRows_.size == 0U) {
            return;
        }
        // Both partners publish credits even if clipping leaves one with no rows.
        const auto local = ownerRows_.VectorRows(AscendC::GetSubBlockIdx()).Clip(chunk_.rows);
        vector_.ProcessV1FeatureSlices(local.start, local.size);
    }

    __aicore__ inline void ConsumeDxAndProduceV1()
    {
        vector_.RestoreDgamma(chunk_.rowBegin != 0U);
        const uint32_t next = chunk_.rowBegin + chunk_.rows;
        if (!CanOverlapV1() || !vector_.CanPauseV6() || next == n_) {
            vector_.ProcessFullV6(V6Part::FULL);
            return;
        }

        vector_.ProcessFullV6(V6Part::BEFORE_V1);
        AscendC::PipeBarrier<PIPE_ALL>();
        const auto current = chunk_;
        SetChunkState(next, current.parity ^ 1U);
        ProduceV1FeatureSlices();
        SetChunkState(current.rowBegin, current.parity);
        AscendC::PipeBarrier<PIPE_ALL>();
        vector_.ProcessFullV6(V6Part::AFTER_V1);
    }

    __aicore__ inline void RunC1aUb()
    {
        const auto range = ownerRows_.Clip(chunk_.rows);
        if (range.size == 0U) {
            return;
        }
        GM_ADDR dup = TaskPointer(layout_.dup, 0U, d_);
        const bool needsUbCredit = NeedsUbCredit();
        if (r_ <= HC_GRAD_C1A_TILE_N) {
            RunChunkC1aToUb<D_T, HC_GRAD_CUBE_TILE_M_A5, HC_GRAD_C1A_TILE_N>(*gemm_.resource, dup, gmWUp_, range, d_,
                                                                             r_, needsUbCredit);
        } else if (r_ <= HC_GRAD_C1A_UB_TILE_N) {
            RunChunkC1aToUb<D_T, HC_GRAD_C1A_UB_TILE_M, HC_GRAD_C1A_UB_TILE_N>(*gemm_.resource, dup, gmWUp_, range, d_,
                                                                               r_, needsUbCredit);
        } else {
            RunChunkC1aToUb<D_T, HC_GRAD_A5_WIDE_TILE_M, HC_GRAD_A5_WIDE_TILE_N>(*gemm_.resource, dup, gmWUp_, range,
                                                                                 d_, r_, needsUbCredit);
        }
    }

    __aicore__ inline void ConsumeC1aUb()
    {
        const auto range = ownerRows_.Clip(chunk_.rows);
        // A single DX bank must be released before the next paired DX can write.
        const bool release = chunk_.rowBegin != 0U && CanOverlapV1();
        if (release) {
            Catlass::Arch::CrossCoreFlag readers{HC_GRAD_A5_DX_SLOT_FREE};
            Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE2>(readers);
        }
        if (range.size != 0U) {
            if (NeedsUbCredit()) {
                // The V1 credits are already live. Release the Fixpipe destination
                // only after WConcat or V6 has retired the previous UB footprint.
                AscendC::PipeBarrier<PIPE_ALL>();
                Catlass::Arch::CrossCoreFlag freeUb{HC_GRAD_C1A_UB_FREE};
                Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE3>(freeUb);
            }
            AscendC::CrossCoreWaitFlag<HC_GRAD_A5_EDGE_MODE, PIPE_V>(HC_GRAD_C1A_UB_READY);
            const auto local = range.VectorRows(AscendC::GetSubBlockIdx());
            if (local.size != 0U) {
                vector_.ProcessV3FromC1aUb(local.start, local.size);
            }
        }
        if (release) {
            AscendC::CrossCoreWaitFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE3>(HC_GRAD_A5_DX_SLOT_FREE);
        }
        if (!UsePairedDxCredit()) {
            credit_.PublishChunkInput(HcGradCreditSync::CHUNK_V3_READY);
        } else if (range.size != 0U) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            Catlass::Arch::CrossCoreFlag ready{HC_GRAD_A5_PAIRED_DX_READY};
            Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_EDGE_MODE, PIPE_MTE3>(ready);
        }
    }
#endif

    // V3 consumes dAct and produces both projection operands. V6 may run
    // alongside the two weight GEMMs once DX is visible on every Vector core.
    __aicore__ inline void ProcessAfterV1(uint32_t& prefetchedRows)
    {
        if ASCEND_IS_AIC {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            RunC1aUb();
            const bool pairedDx = UsePairedDxCredit();
            if (!pairedDx) {
                credit_.WaitChunkStage(HcGradCreditSync::CHUNK_V3_READY);
            }
            RunDx(0U, chunk_.rows);
            // Only V6 needs all DX stores. C1b and G56 can start MTE2
            // as soon as every pair's V3 projection is readable.
            credit_.PublishChunkOutput<HcGradCreditSync::CHUNK_DX_READY>();
            if (pairedDx) {
                AscendC::CrossCoreWaitFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE2>(HC_GRAD_A5_PROJECTION_READABLE);
            }
#else
            credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1A_INPUT_READY);
            if (StreamA2Rows()) {
                const uint32_t half = chunk_.rows / 2U;
                RunC1a(0U, half);
                credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1A_SUFFIX_READY);
                RunC1a(0U, half, half);
            } else {
                RunC1a(0U, chunk_.rows);
            }
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1A_OUTPUT_READY);
            if (StreamA2Rows()) {
                credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1B_INPUT_READY);
            }
            RunC1b(0U, 1U);
            credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_DX_INPUT_READY);
            RunDx(0U, chunk_.rows);
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_DX_OUTPUT_READY);
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
            RunC1b(1U);
            if (pack_.end != 0U) {
                credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1B_READ_DONE);
            }
#else
            if (!RunG56First()) {
                RunC1b();
            }
#endif
        } else {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            ConsumeC1aUb();
            credit_.WaitChunkStage(HcGradCreditSync::CHUNK_DX_READY);
            ConsumeDxAndProduceV1();
#else
            credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1A_OUTPUT_READY);
            const bool fused = ProduceV3();
            if (!fused && pack_.end != 0U) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                credit_.SameKindBarrier();
                vector_.PackCubeOperand(Pointer(pack_.packed), G56Matrix(), chunk_.rows, r_ + c_, g56Rows_);
            }
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_DX_INPUT_READY);
            prefetchedRows = PrefetchNextV1();
            credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_DX_OUTPUT_READY);
            vector_.RestoreDgamma(chunk_.rowBegin != 0U);
            vector_.ProcessFullV6();
#endif
            if constexpr (HAS_GAMMA) {
                vector_.SaveChunkDgamma(chunk_.rows == n_ - chunk_.rowBegin);
                if (chunk_.rows == n_ - chunk_.rowBegin) {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
                    if (vector_.DgammaNeedsReduction()) {
                        credit_.JoinAivWritesForReads();
                    }
#else
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    credit_.SameKindBarrier();
#endif
                }
            }
        }
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
    // A single full N tile lets C1b share dUp across both halves. The same
    // 128 x 256 tile fits two 320-deep L1 panels for both weight gradients.
    static constexpr uint32_t LONG_WEIGHT_PANEL_K = 320U;

    __aicore__ inline bool UseLongWeightPanel() const
    {
        return r_ == HC_GRAD_PROJECTION_TILE_N && chunk_.rows % LONG_WEIGHT_PANEL_K == 0U;
    }

    __aicore__ inline bool StreamA2Rows() const
    {
        return pack_.end != 0U && chunk_.rows == HC_GRAD_CHUNK_ROWS && n_ >= 3U * HC_GRAD_CHUNK_ROWS;
    }

    __aicore__ inline void ProduceA2ChunkV1(uint32_t prefetchedRows)
    {
        const bool first = chunk_.rowBegin == 0U;
        if (!first && !layout_.recomputeDirect) {
            // A short chunk may give a row to a different AIV. Drain V6 reads before V1 reuses direct.
            AscendC::PipeBarrier<PIPE_ALL>();
            credit_.SameKindBarrier();
        }
        if (first && pack_.end != 0U) {
            vector_.PackCubeOperand(Pointer(pack_.wUp), gmWUp_, d_, r_, r_);
        }
        if (StreamA2Rows()) {
            // C1a reads dup while the Vector cores finish the second half.
            const uint32_t half = chunk_.rows / 2U;
            vector_.ProcessFullV1Slab(prefetchedRows, half - prefetchedRows);
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1A_INPUT_READY);
            vector_.ProcessFullV1Slab(half, half);
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1A_SUFFIX_READY);
            if (!first) {
                credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1B_READ_DONE);
            }
            vector_.ProcessFullV1Act();
            credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1B_INPUT_READY);
            return;
        }
        if (pack_.end != 0U && !first) {
            credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1B_READ_DONE);
        }
        if (prefetchedRows != 0U) {
            vector_.ProcessFullV1Act();
            vector_.ProcessFullV1Slab(prefetchedRows, chunk_.rows - prefetchedRows);
        } else {
            ProduceV1();
        }
        credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_C1A_INPUT_READY);
    }

    __aicore__ inline uint32_t PrefetchNextV1()
    {
        const uint32_t next = chunk_.rowBegin + chunk_.rows;
        if (!HAS_GAMMA || !hasGate_ || !layout_.duplicateV1Operands || !layout_.recomputeDirect || next >= n_ ||
            !vector_.CanUseFullV1Slabs()) {
            return 0U;
        }
        const uint32_t rows = ::Min(fullBatchRows_, n_ - next);
        const uint32_t count = ::Min(rows, HC_GRAD_TASK_ROWS);
        vector_.SetChunk(next, rows, ::CeilDiv(rows, taskRows_), chunk_.parity ^ 1U);
        vector_.ProcessFullV1Slab(0U, count);
        vector_.SetChunk(chunk_.rowBegin, chunk_.rows, chunk_.taskCount, chunk_.parity);
        return count;
    }
#endif

    CATLASS_DEVICE void BeginChunk(uint32_t rowBegin, uint32_t index)
    {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        // A temporary V1 prefetch must not switch the current V6 reader's buffers.
        if (projectionTail_ != 0U && n_ - rowBegin < fullBatchRows_) {
            SelectA5TailBuffers(layout_, projectionTail_, index & 1U, d_, r_);
            if ASCEND_IS_AIV {
                vector_.SetTailBuffers(layout_);
            }
            index = 0U;
        }
#endif
        SetChunkState(rowBegin, index);
    }

    __aicore__ inline void ProcessChunks()
    {
        uint32_t prefetchedRows = 0U;
        for (uint32_t rowBegin = 0U, chunk = 0U; rowBegin < n_; rowBegin += chunk_.rows, ++chunk) {
            BeginChunk(rowBegin, chunk);
            // AIV can fill this chunk's operand bank while AIC finishes the previous G56.
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
            if ASCEND_IS_AIV {
                ProduceA2ChunkV1(prefetchedRows);
            }
#else
            if ASCEND_IS_AIV {
                if (chunk != 0U && !CanOverlapV1()) {
                    // Materialized direct has one slot. V1 must not overwrite
                    // a row until its V6 reader, possibly a different AIV, retires.
                    Catlass::Arch::CrossCoreFlag readers{HC_GRAD_A5_DX_SLOT_FREE};
                    Catlass::Arch::CrossCoreSetFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE2>(readers);
                    AscendC::CrossCoreWaitFlag<HC_GRAD_A5_SAME_KIND_MODE, PIPE_MTE3>(readers.id);
                }
                if (chunk == 0U || !CanOverlapV1() || !vector_.CanPauseV6()) {
                    ProduceV1FeatureSlices();
                }
                if (chunk == 0U) {
                    // V3 publishes the DX weights after C1a has consumed WUp.
                    AscendC::PipeBarrier<PIPE_ALL>();
                    vector_.PrepareWeights();
                }
            }
#endif
            ProcessAfterV1(prefetchedRows);
            const bool lastChunk = chunk_.rows == n_ - rowBegin;
            if ASCEND_IS_AIV {
                if constexpr (HAS_GAMMA) {
                    if (lastChunk) {
                        vector_.FinishDgamma();
                    }
                }
            }
            if ASCEND_IS_AIC {
                RunG56(chunk != 0U);
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
                if (RunG56First()) {
                    RunC1b();
                }
                if (lastChunk) {
                    credit_.PublishChunkOutput<HcGradCreditSync::CHUNK_DW_READY>();
                }
#else
                if (pack_.end == 0U || lastChunk) {
                    credit_.PublishA2ChunkEdge(HcGradCreditSync::A2_G56_READ_DONE);
                }
#endif
            }
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
            if ASCEND_IS_AIV {
                if (pack_.end != 0U && lastChunk) {
                    // dWUp has independent FP32 storage. Cast it while G56 writes the other weights.
                    credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_C1B_READ_DONE);
                    vector_.StoreUpGradient();
                }
                if (pack_.end == 0U || lastChunk) {
                    credit_.WaitA2ChunkEdge(HcGradCreditSync::A2_G56_READ_DONE);
                }
            }
#endif
        }
        if ASCEND_IS_AIV {
            // All Cube dW writers have drained before Vector reads their accumulators.
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            credit_.WaitChunkStage(HcGradCreditSync::CHUNK_DW_READY);
            vector_.StoreWeightGradients();
#else
            if (pack_.end == 0U) {
                vector_.StoreUpGradient();
            }
            vector_.StoreDownAndGateGradients();
#endif
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
    }
#endif

    __aicore__ inline void RunC1b(uint32_t firstWave = 0U, uint32_t waveCount = UINT32_MAX)
    {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        {
            constexpr uint32_t tileM = HC_GRAD_A5_WEIGHT_TILE_M;
            constexpr uint32_t tileN = HC_GRAD_A5_WEIGHT_TILE_N;
            constexpr uint32_t l0K = HC_GRAD_A5_WEIGHT_TILE_K;
            constexpr uint32_t l1K = HC_GRAD_A5_WEIGHT_L1_K;
            RunCatlassGemm<D_T, Catlass::layout::ColumnMajor, tileM, tileN, l0K, Catlass::layout::RowMajor, l1K>(
                *gemm_.resource, TaskPointer(layout_.dup, 0U, d_), TaskPointer(layout_.act, 0U, r_),
                Pointer(layout_.dwUpPartial), {d_, r_, chunk_.rows}, d_, r_, r_, chunk_.rowBegin != 0U);
            return;
        }
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (pack_.end != 0U) {
            using A = Catlass::layout::ColumnMajor;
            using B = Catlass::layout::zN;
            auto dup = TaskPointer(layout_.dup, 0U, d_);
            auto out = Pointer(layout_.dwUpPartial);
            const Catlass::GemmCoord shape{d_, r_, chunk_.rows};
            using Panel = HcGradDwPanel<D_T, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N, A, B>;
            if (UseLongWeightPanel()) {
                using WidePanel = HcGradDwPanel<D_T, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, A, B,
                                                LONG_WEIGHT_PANEL_K>;
                RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                               WidePanel::PANEL_K, false, WidePanel>(*gemm_.resource, dup, Pointer(pack_.act), out,
                                                                     shape, d_, r_, r_, chunk_.rowBegin != 0U,
                                                                     firstWave, waveCount);
            } else if (chunk_.rowBegin != 0U && r_ == HC_GRAD_PROJECTION_TILE_N) {
                // The first chunk used a wide C tile. Keep its owner without reading an incomplete 320-row panel.
                using TailPanel = HcGradDwPanel<D_T, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, A, B>;
                if (chunk_.rows % TailPanel::PANEL_K == 0U) {
                    RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K,
                                   B, TailPanel::PANEL_K, false, TailPanel>(
                        *gemm_.resource, dup, Pointer(pack_.act), out, shape, d_, r_, r_, true, firstWave, waveCount);
                } else {
                    RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K,
                                   B>(*gemm_.resource, dup, Pointer(pack_.act), out, shape, d_, r_, r_, true, firstWave,
                                      waveCount);
                }
            } else if (chunk_.rows % Panel::PANEL_K == 0U) {
                RunCatlassGemm<D_T, A, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                               Panel::PANEL_K, false, Panel>(*gemm_.resource, dup, Pointer(pack_.act), out, shape, d_,
                                                             r_, r_, chunk_.rowBegin != 0U, firstWave, waveCount);
            } else {
                RunCatlassGemm<D_T, A, HC_GRAD_C1B_TILE_M_A2, HC_GRAD_WEIGHT_GRAD_TILE_N, HC_GRAD_CUBE_TILE_K, B>(
                    *gemm_.resource, dup, Pointer(pack_.act), out, shape, d_, r_, r_, chunk_.rowBegin != 0U, firstWave,
                    waveCount);
            }
            return;
        }
#endif
        gemm_.RunC1b(TaskPointer(layout_.dup, 0U, d_), TaskPointer(layout_.act, 0U, r_), Pointer(layout_.dwUpPartial),
                     chunk_.rows, r_, d_, fullBatchRows_, chunk_.rowBegin != 0U, firstWave, waveCount);
    }

    __aicore__ inline void RunG56(bool accumulate = false)
    {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        const uint32_t stride = layout_.denseDx != 0U && hasGate_ == 0 ? r_ : g56Rows_;
#endif
        const uint32_t rows = chunk_.rows;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (pack_.end != 0U) {
            using A = Catlass::layout::nZ;
            using B = Catlass::layout::RowMajor;
            auto xn = TaskPointer(layout_.xn, 0U, d_);
            auto out = Pointer(layout_.dwPartial);
            const uint32_t xnStride = xnPanelRows_ == 0U ? d_ : HC_GRAD_A2_XN_PANEL;
            const Catlass::GemmCoord shape{g56Rows_, d_, rows};
            using Panel = HcGradDwPanel<D_T, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, A, B>;
            if (UseLongWeightPanel()) {
                using LongPanel = HcGradDwPanel<D_T, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, A, B,
                                                LONG_WEIGHT_PANEL_K>;
                RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                               LONG_WEIGHT_PANEL_K, false, LongPanel>(*gemm_.resource, Pointer(pack_.packed), xn, out,
                                                                      shape, g56Rows_, xnStride, d_, accumulate, 0U,
                                                                      UINT32_MAX, xnPanelRows_);
            } else if (rows % Panel::PANEL_K == 0U) {
                RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                               Panel::PANEL_K, false, Panel>(*gemm_.resource, Pointer(pack_.packed), xn, out, shape,
                                                             g56Rows_, xnStride, d_, accumulate, 0U, UINT32_MAX,
                                                             xnPanelRows_);
            } else {
                RunCatlassGemm<D_T, A, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N>(
                    *gemm_.resource, Pointer(pack_.packed), xn, out, shape, g56Rows_, xnStride, d_, accumulate, 0U,
                    UINT32_MAX, xnPanelRows_);
            }
            return;
        }
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        const uint32_t weightRows = hasGate_ != 0U ? g56Rows_ : r_;
        RunChunkWeightPanels<D_T>(*gemm_.resource, G56Matrix(), TaskPointer(layout_.xn, 0U, d_),
                                  Pointer(layout_.dwPartial), rows, d_, weightRows, fullBatchRows_, accumulate);
#else
        gemm_.RunG56MergedPacked(G56Matrix(), TaskPointer(layout_.xn, 0U, d_), Pointer(layout_.dwPartial), rows, r_, d_,
                                 stride, gateRows_, hasGate_ != 0, fullBatchRows_, accumulate, xnPanelRows_);
#endif
    }

    __aicore__ inline GM_ADDR G56Matrix() const
    {
        // Without a gate, G56 and DX both consume the same dense ddown matrix.
        return layout_.denseDx != 0U && hasGate_ == 0 ? DxMatrix(0U) : TaskPointer(layout_.packed, 0U, g56Rows_);
    }

    __aicore__ inline GM_ADDR TaskPointer(uint64_t offset, uint32_t task, uint32_t rowStride) const
    {
        return workspace_ + layout_.TaskBufferOffset(offset, task, workspaceSlots_,
                                                     static_cast<uint64_t>(taskRows_) * rowStride * sizeof(D_T),
                                                     chunk_.parity);
    }

    __aicore__ inline GM_ADDR TaskPointerF32(uint64_t offset, uint32_t task, uint32_t rowStride) const
    {
        return workspace_ + layout_.TaskBufferOffset(offset, task, workspaceSlots_,
                                                     static_cast<uint64_t>(taskRows_) * rowStride * sizeof(float),
                                                     chunk_.parity);
    }

    __aicore__ inline GM_ADDR SlotPointerF32(uint64_t offset, uint32_t task, uint64_t elements) const
    {
        return workspace_ + layout_.TaskBufferOffset(offset, task, workspaceSlots_, elements * sizeof(float));
    }

    __aicore__ inline GM_ADDR Pointer(uint64_t offset) const
    {
        return workspace_ + offset;
    }

    __aicore__ inline void RunC1a(uint32_t task, uint32_t rows, uint32_t firstRow = 0U)
    {
        GM_ADDR dactPartial =
            SlotPointerF32(layout_.dactPartial, task, static_cast<uint64_t>(splitkFactor_) * taskRows_ * r_);
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (pack_.end != 0U) {
            GM_ADDR dup = TaskPointer(layout_.dup, task, d_) + static_cast<uint64_t>(firstRow) * d_ * sizeof(D_T);
            GM_ADDR out = dactPartial + static_cast<uint64_t>(firstRow) * r_ * sizeof(float);
            RunCatlassGemm<D_T, Catlass::layout::RowMajor, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N,
                           HC_GRAD_CUBE_TILE_K, Catlass::layout::zN, HC_GRAD_PROJECTION_L1_TILE_K, true>(
                *gemm_.resource, dup, Pointer(pack_.wUp), out, {rows, r_, d_}, d_, r_, r_);
            return;
        }
#endif
        gemm_.RunC1a(TaskPointer(layout_.dup, task, d_), gmWUp_, dactPartial, rows, r_, d_);
    }

    __aicore__ inline GM_ADDR DxMatrix(uint32_t task) const
    {
        return layout_.denseDx != 0U ? Pointer(layout_.denseDx) : TaskPointer(layout_.packed, task, g56Rows_);
    }

    __aicore__ inline void RunDx(uint32_t task, uint32_t rows)
    {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        GM_ADDR dxOut = TaskPointerF32(layout_.dx2, task, d_);
        const uint32_t k = r_ + (hasGate_ != 0U ? c_ : 0U);
        GM_ADDR weights = hasGate_ != 0U ? Pointer(layout_.wConcat) : gmWDown_;
        GM_ADDR projection = G56Matrix();
        if (n_ > fullBatchRows_) {
            RunChunkDx<D_T, true>(*gemm_.resource, projection, weights, dxOut, fullBatchRows_, k, d_,
                                  ownerRows_.Clip(rows), UsePairedDxCredit());
        } else {
            RunChunkDx<D_T, false>(*gemm_.resource, projection, weights, dxOut, fullBatchRows_, k, d_, {0U, rows},
                                   false);
        }
#else
        const bool dense = layout_.denseDx != 0U;
        const uint32_t stride = dense ? r_ + (hasGate_ != 0U ? c_ : 0U) : g56Rows_;
        GM_ADDR dxOut = TaskPointerF32(layout_.dx2, task, d_);
        const uint32_t tailRows = n_ > fullBatchRows_ ? n_ % fullBatchRows_ : 0U;
        if (pack_.end != 0U) {
            using A = Catlass::layout::zN;
            using B = Catlass::layout::RowMajor;
            RunCatlassGemm<D_T, A, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                           HC_GRAD_PROJECTION_L1_TILE_K, false, HcGradDxPipeline<D_T, A> >(
                *gemm_.resource, Pointer(pack_.packed), Pointer(layout_.wConcat), dxOut, {rows, d_, r_ + c_}, g56Rows_,
                d_, d_, false, 0U, UINT32_MAX, 0U, tailRows);
            return;
        }
        gemm_.RunDx(DxMatrix(task), gmWDown_, gmWGate_, Pointer(layout_.wConcat), dxOut, rows, d_, r_, c_, stride,
                    hasGate_ != 0U, tailRows);
#endif
    }

    uint32_t n_{0};
    uint32_t c_{0};
    uint32_t r_{0};
    uint32_t d_{0};
    uint32_t taskRows_{HC_GRAD_TASK_ROWS};
    uint32_t taskCount_{0};
    uint32_t workspaceSlots_{0};
    uint32_t splitkFactor_{0};
    uint32_t hasGate_{0};
    uint32_t g56Rows_{0};
    uint32_t gateRows_{0};
    uint32_t aicNum_{0};
    uint32_t xnPanelRows_{0U};
    GM_ADDR workspace_{nullptr};
    GM_ADDR gmWUp_{nullptr};
    GM_ADDR gmWDown_{nullptr};
    GM_ADDR gmWGate_{nullptr};
    uint32_t fullBatchRows_{0};
    ChunkState chunk_{};
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
    HcGradA2WeightNzLayout pack_{};
#elif HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    C1aRowRange ownerRows_{};
    uint64_t projectionTail_{0};
#endif
    HcGradWorkspaceLayout layout_;
    HcGradCreditSync credit_;
    GemmT gemm_;
    HcGradVector<D_T, HAS_GAMMA> vector_;
};

} // namespace TextGatedResidualGrad

#endif // TEXT_GATED_RESIDUAL_GRAD_KERNEL_COMMON_H
