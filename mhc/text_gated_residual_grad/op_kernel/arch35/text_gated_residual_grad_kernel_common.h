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

// Ascend 950 and Atlas A2/A3 share Init/Process/RunCube. Each entry header supplies its Cube backend
// and tiles. USE_DUP_T/G56_PACKED_T remain available for transpose fallback paths.
template <typename D_T, int HAS_GAMMA, class GemmT, bool USE_DUP_T, bool G56_PACKED_T = true>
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
                vector_.SetBlockedG56Xn(panelG56_, preparedG56_);
            }
#endif
        }
    }

    __aicore__ inline void Process()
    {
        // Empty token input still requires zeroing nonempty dw/dgamma outputs, but must bypass credit/ring scheduling.
        // With workspaceSlots=0, TaskPointer modulo operations or a DGAMMA step can hang the kernel.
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
        if ASCEND_IS_AIV {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            if (!fullBatch_) {
                vector_.PrepareWeights();
            }
#else
            vector_.PrepareWeights();
#endif
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (fullBatch_) {
            // The first V1 publication also orders the concatenated weights.
            ProcessChunkedFullBatch();
            return;
        }
        if constexpr (!producerConsumer_) {
            AscendC::SyncAll<false>();
        }
#elif HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        if constexpr (HAS_GAMMA) {
            if (fullBatch_) {
                ProcessChunkedFullBatch();
                return;
            }
        }
        if constexpr (!producerConsumer_) {
            AscendC::SyncAll<false>();
        }
#else
        AscendC::SyncAll<false>();
#endif
        ProcessTokenPipeline();
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A2 && HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
        if (producerConsumer_) {
            AscendC::SyncAll<false>();
        }
#endif
        // Bounded mode has already reduced every per-task dW partial into the FP32 accumulators.
        if ASCEND_IS_AIV {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            // Reduction and cast assign different ranges to each Vector core.
            credit_.JoinAivWritesForReads();
#endif
            vector_.StoreWeightGradients();
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
        AscendC::SyncAll<false>();
#endif
    }

private:
    CATLASS_DEVICE void InitSchedule(const TextGatedResidualGradTilingDataArch35* tilingData, GM_ADDR workspace)
    {
        taskRows_ = static_cast<uint32_t>(tilingData->taskRows);
        fullBatchRows_ = static_cast<uint32_t>(tilingData->fullBatchRows);
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A2 && HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
        lowpDx_ = tilingData->lowpDx != 0;
#endif
        n_ = static_cast<uint32_t>(tilingData->n);
        c_ = static_cast<uint32_t>(tilingData->c);
        r_ = static_cast<uint32_t>(tilingData->r);
        d_ = static_cast<uint32_t>(tilingData->d);
        taskCount_ = static_cast<uint32_t>(tilingData->taskCount);
        workspaceSlots_ = static_cast<uint32_t>(tilingData->workspaceSlots);
        splitkFactor_ = static_cast<uint32_t>(tilingData->splitkFactor);
        hasGate_ = static_cast<uint32_t>(tilingData->hasGate);
        scheduleBeatCount_ = static_cast<uint32_t>(tilingData->scheduleBeatCount);
        aicNum_ = static_cast<uint32_t>(tilingData->aicNum);
        xnPanelRows_ = tilingData->xnPanelRows;
        workspace_ = workspace;
        // A5 only chooses a full-batch chunk for inputs with gamma.
        fullBatch_ = (HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5 || HAS_GAMMA) &&
                     tilingData->scheduleMode == HC_GRAD_FULL_BATCH_SCHEDULE;
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A2 && HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
        producerConsumer_ = (tilingData->scheduleMode != 0) && !USE_DUP_T && !G56_PACKED_T;
#endif
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A5
        singleTask_ = tilingData->directWeightOutput != 0;
#endif
    }

    CATLASS_DEVICE void InitWorkspaceLayout(const TextGatedResidualGradTilingDataArch35* tilingData)
    {
        const uint32_t retainedRows = fullBatch_ ? fullBatchRows_ : 0U;
        const uint32_t denseColumns = r_ + (hasGate_ != 0U ? c_ : 0U);
        const uint32_t dxColumns =
            HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5 && fullBatch_ ? HcGradAlign16(r_ + HcGradAlign16(c_)) : denseColumns;
        layout_ = BuildHcGradWorkspaceLayout(workspaceSlots_, splitkFactor_, static_cast<uint32_t>(tilingData->aivNum),
                                             c_, static_cast<uint32_t>(tilingData->h), r_, d_, sizeof(D_T),
                                             HAS_GAMMA != 0, USE_DUP_T, taskRows_, retainedRows, fullBatch_, dxColumns,
                                             tilingData->recomputeDirect != 0, fullBatch_, fullBatch_ && !lowpDx_,
                                             fullBatch_);
        gmDwDown_ = Pointer(layout_.dwDownAccum);
        gmDwUp_ = Pointer(layout_.dwUpAccum);
        gmDwGate_ = Pointer(layout_.dwGateAccum);
        g56Rows_ = layout_.g56Rows;
        gateRows_ = layout_.gateRows;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (tilingData->weightPackOffset != 0U) {
            pack_ = BuildHcGradA2WeightNzLayout(tilingData->weightPackOffset, fullBatchRows_, c_, r_, d_);
        }
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        panelG56_ = tilingData->panelG56;
        preparedG56_ = tilingData->preparedG56;
        c1aToUb_ = tilingData->c1aToUb;
#endif
    }

    __aicore__ inline void ProcessTokenPipeline()
    {
        HcGradScheduler<USE_DUP_T, G56_PACKED_T> scheduler(taskCount_, workspaceSlots_, HAS_GAMMA != 0);
        for (uint32_t beatIndex = 0; beatIndex < scheduleBeatCount_ && !scheduler.Done(); ++beatIndex) {
            const HcGradBeat beat = scheduler.Next();
            if (!producerConsumer_) {
                ProcessSynchronizedBeat(beat);
                continue;
            }
            // Both sides share the beat sequence; credits provide cross-side readiness and slot reuse.
            ProcessCubeCredits(beat);
            ProcessVectorCredits(beat);
#if HC_GRAD_NPU_ARCH != HC_GRAD_ARCH_A2
            if constexpr (HAS_GAMMA) {
                SynchronizeDgamma(beat);
            }
#endif
        }
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2 || HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    __aicore__ inline void SetChunkState(uint32_t rowBegin, uint32_t chunk)
    {
        const uint32_t remaining = n_ - rowBegin;
        chunk_.rowBegin = rowBegin;
        chunk_.rows = remaining < fullBatchRows_ ? remaining : fullBatchRows_;
        chunk_.taskCount = (chunk_.rows + taskRows_ - 1U) / taskRows_;
        chunk_.parity = chunk & 1U;
        if ASCEND_IS_AIV {
            vector_.SetChunk(rowBegin, chunk_.rows, chunk_.taskCount, chunk_.parity);
        }
    }

    __aicore__ inline void ProduceV1()
    {
        if ASCEND_IS_AIV {
            if (!vector_.TryProcessFullV1()) {
                for (uint32_t task = 0; task < chunk_.taskCount; ++task) {
                    vector_.Process(HcGradVectorOp::V1, task);
                }
            }
        }
    }

    __aicore__ inline bool ProduceV3()
    {
        if (!vector_.TryProcessV3FullBatch()) {
            for (uint32_t task = 0; task < chunk_.taskCount; ++task) {
                vector_.Process(HcGradVectorOp::REDUCE_DACT, task);
                vector_.Process(HcGradVectorOp::V3, task);
            }
            return false;
        }
        return true;
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    __aicore__ inline void ProcessC1aV3Ub()
    {
        const bool needsPreviousG56 = chunk_.rowBegin != 0U;
        if ASCEND_IS_AIC {
            if (needsPreviousG56) {
                credit_.PublishChunkOutput<HcGradCreditSync::CHUNK_G56_READ_DONE>();
            }
            credit_.WaitChunkStage(HcGradCreditSync::CHUNK_V1_READY);
            RunChunkC1aToUb<D_T>(*gemm_.resource, TaskPointer(layout_.dup, 0U, d_), gmWUp_, chunk_.rows);
        }
        if ASCEND_IS_AIV {
            const uint32_t cube = AscendC::GetBlockIdx() / 2U;
            const auto range = ChunkC1aRange(chunk_.rows, cube);
            if (range.size != 0U) {
                // Drain V1 and opening WConcat before granting write access
                // to the local UB. The next chunk issues a fresh credit.
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(HC_GRAD_C1A_UB_FREE);
            }
            if (needsPreviousG56) {
                // The previous G56 owns the shared prepared operand until its final read.
                credit_.WaitChunkStage(HcGradCreditSync::CHUNK_G56_READ_DONE);
            }
            if (range.size != 0U) {
                const uint32_t rows = range.size / 2U;
                const uint32_t begin = range.start + AscendC::GetSubBlockIdx() * rows;
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(HC_GRAD_C1A_UB_READY);
                vector_.ProcessV3FromC1aUb(begin, rows);
            }
            credit_.PublishChunkInput(HcGradCreditSync::CHUNK_V3_READY);
        }
    }
#endif

    // V3 consumes dAct and produces both projection operands. V6 may run
    // alongside the two weight GEMMs once DX is visible on every Vector core.
    __aicore__ inline void ProcessAfterV1(uint32_t& prefetchedRows)
    {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        const bool direct = c1aToUb_ && chunk_.rows % 32U == 0U;
        if (direct) {
            ProcessC1aV3Ub();
        }
#endif
        if ASCEND_IS_AIC {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            if (!direct) {
                credit_.WaitChunkStage(HcGradCreditSync::CHUNK_V1_READY);
                RunC1a(0U, chunk_.rows);
                credit_.PublishChunkOutput<HcGradCreditSync::CHUNK_C1A_READY>();
            }
            credit_.WaitChunkStage(HcGradCreditSync::CHUNK_V3_READY);
            RunDx(0U, chunk_.rows);
            credit_.PublishChunkOutput<HcGradCreditSync::CHUNK_DX_READY>();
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
            RunC1b();
#endif
        } else {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
            if (!direct) {
                credit_.WaitChunkStage(HcGradCreditSync::CHUNK_C1A_READY);
                ProduceV3();
                credit_.PublishChunkInput(HcGradCreditSync::CHUNK_V3_READY);
            }
            credit_.WaitChunkStage(HcGradCreditSync::CHUNK_DX_READY);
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
#endif
            vector_.RestoreDgamma(chunk_.rowBegin != 0U);
            vector_.ProcessFullV6();
            if constexpr (HAS_GAMMA) {
                vector_.Process(HcGradVectorOp::DGAMMA, HC_GRAD_NO_TASK);
                if (chunk_.rows == n_ - chunk_.rowBegin) {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
                    credit_.JoinAivWritesForReads();
#else
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    credit_.SameKindBarrier();
#endif
                }
            }
        }
    }

#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
    __aicore__ inline bool StreamA2Rows() const
    {
        return pack_.end != 0U && chunk_.rows == HC_GRAD_CHUNK_ROWS && n_ >= 3U * HC_GRAD_CHUNK_ROWS;
    }

    __aicore__ inline void ProduceA2ChunkV1(uint32_t prefetchedRows)
    {
        const bool first = chunk_.rowBegin == 0U;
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
        const uint32_t rows = AscendC::Std::min(fullBatchRows_, n_ - next);
        const uint32_t count = AscendC::Std::min(rows, HC_GRAD_TASK_ROWS);
        vector_.SetChunk(next, rows, (rows + taskRows_ - 1U) / taskRows_, chunk_.parity ^ 1U);
        vector_.ProcessFullV1Slab(0U, count);
        vector_.SetChunk(chunk_.rowBegin, chunk_.rows, chunk_.taskCount, chunk_.parity);
        return count;
    }
#endif

    __aicore__ inline void ProcessChunkedFullBatch()
    {
        uint32_t prefetchedRows = 0U;
        for (uint32_t rowBegin = 0U, chunk = 0U; rowBegin < n_; rowBegin += fullBatchRows_, ++chunk) {
            SetChunkState(rowBegin, chunk);
            // AIV can fill this chunk's operand bank while AIC finishes the previous G56.
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
            if ASCEND_IS_AIV {
                ProduceA2ChunkV1(prefetchedRows);
            }
#else
            ProduceV1();
            if ASCEND_IS_AIV {
                credit_.PublishChunkInput(HcGradCreditSync::CHUNK_V1_READY);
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
                        vector_.Process(HcGradVectorOp::REDUCE_DGAMMA, HC_GRAD_NO_TASK);
                    }
                }
            }
            if ASCEND_IS_AIC {
                RunG56(chunk != 0U);
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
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
        if (panelG56_) {
            constexpr uint32_t tileM = 192U;
            constexpr uint32_t tileN = 320U;
            constexpr uint32_t l0K = 48U;
            constexpr uint32_t l1K = 192U;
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
            if (chunk_.rows % Panel::PANEL_K == 0U) {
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
        if (fullBatch_) {
            gemm_.RunC1b(TaskPointer(layout_.dup, 0U, d_), TaskPointer(layout_.act, 0U, r_),
                         Pointer(layout_.dwUpPartial), chunk_.rows, r_, d_, chunk_.rowBegin != 0U, firstWave,
                         waveCount);
        } else {
            gemm_.RunC1b(TaskPointer(layout_.dup, 0U, d_), TaskPointer(layout_.act, 0U, r_), gmDwUp_, n_, r_, d_);
        }
    }

    __aicore__ inline void RunG56(bool accumulate = false)
    {
        const uint32_t stride = fullBatch_ && hasGate_ == 0 ? r_ : g56Rows_;
        const uint32_t rows = fullBatch_ ? chunk_.rows : n_;
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (pack_.end != 0U) {
            using A = Catlass::layout::nZ;
            using B = Catlass::layout::RowMajor;
            auto xn = TaskPointer(layout_.xn, 0U, d_);
            auto out = Pointer(layout_.dwPartial);
            const uint32_t xnStride = xnPanelRows_ == 0U ? d_ : HC_GRAD_A2_XN_PANEL;
            const Catlass::GemmCoord shape{g56Rows_, d_, rows};
            using Panel = HcGradDwPanel<D_T, HC_GRAD_WEIGHT_GRAD_TILE_M, HC_GRAD_PROJECTION_TILE_N, A, B>;
            if (rows % Panel::PANEL_K == 0U) {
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
        if (panelG56_) {
            GM_ADDR xn = TaskPointer(layout_.xn, 0U, d_);
            GM_ADDR dw = Pointer(layout_.dwPartial);
            if (preparedG56_) {
                RunChunkWeightPanels<D_T, true>(*gemm_.resource, Pointer(layout_.dact), xn, dw, rows, accumulate);
            } else {
                RunChunkWeightPanels<D_T, false>(*gemm_.resource, G56Matrix(), xn, dw, rows, accumulate);
            }
            return;
        }
#endif
        gemm_.RunG56MergedPacked(G56Matrix(), TaskPointer(layout_.xn, 0U, d_), Pointer(layout_.dwPartial), rows, r_, d_,
                                 stride, gateRows_, hasGate_ != 0, accumulate);
    }

    __aicore__ inline GM_ADDR G56Matrix() const
    {
        // Without a gate, G56 and DX both consume the same dense ddown matrix.
        return fullBatch_ && hasGate_ == 0 ? DxMatrix(0U) : TaskPointer(layout_.packed, 0U, g56Rows_);
    }

    __aicore__ inline void ProcessSynchronizedBeat(const HcGradBeat& beat)
    {
        if ASCEND_IS_AIC {
            RunCube(beat.cubeOp, beat.cubeTask);
            RunCube(beat.cubeOp2, beat.cubeTask2);
        }
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < HC_GRAD_VECTOR_OPS_PER_BEAT; ++i) {
                if (beat.vectorOp[i] != HcGradVectorOp::NONE) {
                    vector_.Process(beat.vectorOp[i], beat.vectorTask[i]);
                }
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        AscendC::SyncAll<false>();
    }

    __aicore__ inline void ProcessCubeCredits(const HcGradBeat& beat)
    {
        if ASCEND_IS_AIC {
            const bool hasCube = (beat.cubeOp != HcGradCubeOp::NONE) || (beat.cubeOp2 != HcGradCubeOp::NONE);
            credit_.WaitCubeDeps(beat.cubeOp, beat.cubeTask);
            RunCube(beat.cubeOp, beat.cubeTask);
            credit_.WaitCubeDeps(beat.cubeOp2, beat.cubeTask2);
            RunCube(beat.cubeOp2, beat.cubeTask2);
            if (hasCube) {
                credit_.SameKindBarrier();
                credit_.MarkCube(beat.cubeOp, beat.cubeTask);
                credit_.MarkCube(beat.cubeOp2, beat.cubeTask2);
            }
        }
    }

    __aicore__ inline void ProcessVectorCredits(const HcGradBeat& beat)
    {
        if ASCEND_IS_AIV {
            bool hasVector = false;
            for (uint32_t i = 0; i < HC_GRAD_VECTOR_OPS_PER_BEAT; ++i) {
                if (beat.vectorOp[i] != HcGradVectorOp::NONE) {
                    credit_.WaitVectorDeps(beat.vectorOp[i], beat.vectorTask[i]);
                    vector_.Process(beat.vectorOp[i], beat.vectorTask[i]);
                    hasVector = true;
                }
            }
            if (hasVector) {
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                credit_.SameKindBarrier();
                for (uint32_t i = 0; i < HC_GRAD_VECTOR_OPS_PER_BEAT; ++i) {
                    credit_.MarkVector(beat.vectorOp[i], beat.vectorTask[i]);
                }
            }
        }
    }

    __aicore__ inline void SynchronizeDgamma(const HcGradBeat& beat)
    {
        // DGAMMA publishes per-core partials before the next beat reads them.
        for (uint32_t i = 0; i < HC_GRAD_VECTOR_OPS_PER_BEAT; ++i) {
            if (beat.vectorOp[i] == HcGradVectorOp::DGAMMA) {
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
                if ASCEND_IS_AIV {
                    credit_.JoinAivWritesForReads();
                }
#else
                AscendC::SyncAll<false>();
#endif
                break;
            }
        }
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

    __aicore__ inline uint32_t Rows(uint32_t task) const
    {
        const uint32_t rowBegin = task * taskRows_;
        return n_ - rowBegin < taskRows_ ? n_ - rowBegin : taskRows_;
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

    __aicore__ inline void RunC1(uint32_t task, uint32_t rows)
    {
        RunC1a(task, rows);
        // Bounded mode finishes dW for this task before its ring slot can be reused.
        const uint64_t c1bA = USE_DUP_T ? layout_.dupT : layout_.dup;
        if (singleTask_) {
            gemm_.RunC1b(TaskPointer(c1bA, task, d_), TaskPointer(layout_.act, task, r_), gmDwUp_, rows, r_, d_);
        } else {
            gemm_.RunC1b(TaskPointer(c1bA, task, d_), TaskPointer(layout_.act, task, r_),
                         SlotPointerF32(layout_.dwPartial, task, layout_.dwSlotElems), rows, r_, d_);
        }
    }

    __aicore__ inline GM_ADDR DxMatrix(uint32_t task) const
    {
        return layout_.denseDx != 0U ? Pointer(layout_.denseDx) : TaskPointer(layout_.packed, task, g56Rows_);
    }

    __aicore__ inline void RunDx(uint32_t task, uint32_t rows)
    {
        const bool dense = layout_.denseDx != 0U;
        const uint32_t stride = dense ? r_ + (hasGate_ != 0U ? c_ : 0U) : g56Rows_;
        GM_ADDR dxOut = TaskPointerF32(layout_.dx2, task, d_);
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
        if (panelG56_) {
            RunChunkDx<D_T>(*gemm_.resource, DxMatrix(task), Pointer(layout_.wConcat), dxOut, rows, stride);
            return;
        }
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
        if (pack_.end != 0U) {
            using A = Catlass::layout::zN;
            using B = Catlass::layout::RowMajor;
            RunCatlassGemm<D_T, A, HC_GRAD_PROJECTION_TILE_M, HC_GRAD_PROJECTION_TILE_N, HC_GRAD_CUBE_TILE_K, B,
                           HC_GRAD_PROJECTION_L1_TILE_K, false, HcGradDxPipeline<D_T, A>>(
                *gemm_.resource, Pointer(pack_.packed), Pointer(layout_.wConcat), dxOut, {rows, d_, r_ + c_}, g56Rows_,
                d_, d_);
            return;
        }
#endif
        gemm_.RunDx(DxMatrix(task), gmWDown_, gmWGate_, Pointer(layout_.wConcat), dxOut, rows, d_, r_, c_, stride,
                    hasGate_ != 0U);
    }

    __aicore__ inline void RunCube(HcGradCubeOp op, uint32_t task)
    {
        const uint32_t rows = Rows(task);
        switch (op) {
            case HcGradCubeOp::C1: {
                RunC1(task, rows);
                break;
            }
            case HcGradCubeOp::G56: {
                GM_ADDR packed = TaskPointer(layout_.packed, task, g56Rows_);
                GM_ADDR xn = TaskPointer(layout_.xn, task, d_);
                GM_ADDR dwPartial = SlotPointerF32(layout_.dwPartial, task, layout_.dwSlotElems);
                if (singleTask_) {
                    gemm_.RunG56DirectPacked(packed, xn, gmDwDown_, dwPartial + layout_.dwGateRowElems * sizeof(float),
                                             rows, r_, d_, g56Rows_, gateRows_, hasGate_ != 0);
                } else {
                    gemm_.RunG56MergedPacked(packed, xn, dwPartial, rows, r_, d_, g56Rows_, gateRows_, hasGate_ != 0,
                                             false, xnPanelRows_);
                }
                break;
            }
            case HcGradCubeOp::DX:
                RunDx(task, rows);
                break;
            default:
                break;
        }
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
    uint32_t scheduleBeatCount_{0};
    uint32_t aicNum_{0};
    uint32_t xnPanelRows_{0U};
    GM_ADDR workspace_{nullptr};
    GM_ADDR gmWUp_{nullptr};
    GM_ADDR gmWDown_{nullptr};
    GM_ADDR gmWGate_{nullptr};
    GM_ADDR gmDwUp_{nullptr};
    GM_ADDR gmDwDown_{nullptr};
    GM_ADDR gmDwGate_{nullptr};
    uint32_t fullBatchRows_{0};
    ChunkState chunk_{};
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2
    HcGradA2WeightNzLayout pack_{};
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A2 || HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    static constexpr bool lowpDx_ = false;
    // Both host tilings emit nonzero schedule modes for chunk and token execution.
    static constexpr bool producerConsumer_ = !USE_DUP_T && !G56_PACKED_T;
#else
    bool lowpDx_{false};
    bool producerConsumer_{false};
#endif
#if HC_GRAD_NPU_ARCH == HC_GRAD_ARCH_A5
    bool panelG56_{false};
    bool preparedG56_{false};
    bool c1aToUb_{false};
    static constexpr bool singleTask_ = false;
#else
    bool singleTask_{false};
#endif
    bool fullBatch_{false};
    HcGradWorkspaceLayout layout_;
    HcGradCreditSync credit_;
    GemmT gemm_;
    HcGradVector<D_T, HAS_GAMMA> vector_;
};

} // namespace TextGatedResidualGrad

#endif // TEXT_GATED_RESIDUAL_GRAD_KERNEL_COMMON_H
