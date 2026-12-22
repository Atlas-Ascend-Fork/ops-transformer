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

#include "chunk_kda_fwd_prepare_common.h"

namespace KdaPrepare::Arch22 {

constexpr FixpipeConfig kNzOutputConfig = {CO2Layout::NZ, false};

template <uint32_t Gate>
class ChunkKdaFwdPrepareCube {
    const PrepareKernelArgs& args_;
    TPipe* pipe_ = nullptr;
    uint32_t core_ = 0;
    uint32_t slot_ = 0;
    PrepareWorkItem work_{};
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    TEventID copyReady_{};
    TEventID loadReady_{};
    TEventID abFree_[Shape::kLanesPerGroup]{};
    TEventID matrixReady_{};
    TEventID cFree_{};
    TEventID l1Ready_{};
    TEventID laneFree_[Shape::kLanesPerGroup]{};
    TEventID scoreReleased_{};

    __aicore__ inline LocalTensor<InputT> L1(uint32_t lane, uint32_t byteOffset = 0)
    {
        return l1_.Get<uint8_t>()[lane * L1Layout::kLaneBytes + byteOffset].ReinterpretCast<InputT>();
    }

    __aicore__ inline void CopyNdToNz(LocalTensor<InputT> dst, GlobalTensor<InputT> src, uint32_t rows,
                                      uint32_t columns, uint32_t pitch = Shape::kChunkRows)
    {
        Nd2NzParams params{};
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = columns;
        params.srcDValue = columns;
        params.dstNzNStride = 1;
        params.dstNzC0Stride = pitch;
        DataCopy(dst, src, params);
    }

    __aicore__ inline void WaitCopiesReady()
    {
        SetFlag<HardEvent::MTE2_MTE1>(copyReady_);
        WaitFlag<HardEvent::MTE2_MTE1>(copyReady_);
    }

    __aicore__ inline void WaitLoadsReady()
    {
        SetFlag<HardEvent::MTE1_M>(loadReady_);
        WaitFlag<HardEvent::MTE1_M>(loadReady_);
    }

    __aicore__ inline void WaitMatrixReady()
    {
        SetFlag<HardEvent::M_FIX>(matrixReady_);
        WaitFlag<HardEvent::M_FIX>(matrixReady_);
    }

    __aicore__ inline void LoadMatrixA(LocalTensor<InputT> dst, LocalTensor<InputT> src, uint32_t rows, uint32_t depth,
                                       uint32_t row = 0, uint32_t column = 0)
    {
        LoadData2DParams params{};
        params.repeatTimes = depth / Shape::kFractalSize;
        params.srcStride = Shape::kLoadQSrcStride;
        for (uint32_t r = 0; r < rows / Shape::kFractalSize; ++r) {
            LoadData(dst[r * (depth / Shape::kFractalSize) * (Shape::kFractalSize * Shape::kFractalSize)],
                     src[column * Shape::kChunkRows + (row + Shape::kFractalSize * r) * Shape::kFractalSize], params);
        }
    }

    __aicore__ inline void LoadMatrixBTransposed(LocalTensor<InputT> dst, LocalTensor<InputT> src, uint32_t columns,
                                                 uint32_t depth, uint32_t sourceWidth, uint32_t row = 0,
                                                 uint32_t column = 0)
    {
        LoadData3DParamsV2<InputT> params{};
        params.l1H = 1;
        params.l1W = Shape::kChunkRows;
        params.channelSize = sourceWidth;
        params.kExtension = columns;
        params.mExtension = depth;
        params.kStartPt = column;
        params.mStartPt = row;
        params.strideW = 1;
        params.strideH = 1;
        params.filterW = 1;
        params.filterH = 1;
        params.dilationFilterW = 1;
        params.dilationFilterH = 1;
        params.enTranspose = true;
        LoadData(dst, src, params);
    }

    template <uint32_t Block>
    __aicore__ inline void ComputeBlockProductPair(uint32_t leftOffset, uint32_t rightOffset, uint32_t dstOffset,
                                                   uint32_t aRow, uint32_t aCol, uint32_t bRow, uint32_t bCol,
                                                   uint32_t cRow, uint32_t cCol, bool publishToAkk)
    {
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            auto matA = l0a_.Get<InputT>()[lane * 8192];
            auto matB = l0b_.Get<InputT>()[lane * 16384];
            auto matC = l0c_.Get<float>()[lane * 4096];
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadMatrixA(matA, L1(lane, leftOffset), Block, Block, aRow, aCol);
            LoadMatrixBTransposed(matB, L1(lane, rightOffset), Block, Block, Shape::kChunkRows, bRow, bCol);
            WaitLoadsReady();
            MmadParams mm{};
            mm.m = Block;
            mm.n = Block;
            mm.k = Block;
            mm.cmatrixInitVal = true;
            Mmad(matC, matA, matB, mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
        }
        WaitMatrixReady();
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            auto matC = l0c_.Get<float>()[lane * 4096];
            auto l1Params = FixpipeParamsV220(Block, Block, Block, Shape::kChunkRows, false);
            l1Params.quantPre = kOutputQuantMode;
            Fixpipe<InputT, float, kNzOutputConfig>(L1(lane, dstOffset)[cCol * Shape::kChunkRows + cRow * 16], matC,
                                                    l1Params);
            if (publishToAkk && cRow < work_.rows) {
                const uint32_t validRows = work_.rows - cRow < Block ? work_.rows - cRow : Block;
                auto gmParams = FixpipeParamsV220(Block, validRows, Block, Shape::kChunkRows, false);
                gmParams.quantPre = kOutputQuantMode;
                const int64_t offset = HeadMajorOffset(args_.tiling, work_, work_.head[lane], args_.tiling.valueHeadNum,
                                                       Shape::kChunkRows) +
                                       static_cast<int64_t>(cRow) * Shape::kChunkRows + cCol;
                GlobalTensor<InputT> akkGm;
                akkGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.akk) + offset);
                Fixpipe<InputT, float, CFG_ROW_MAJOR>(akkGm, matC, gmParams);
            }
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
        SetFlag<HardEvent::FIX_MTE1>(l1Ready_);
        WaitFlag<HardEvent::FIX_MTE1>(l1Ready_);
    }

    __aicore__ inline void PreloadValueResidualToL1()
    {
        // Order preceding MTE1/FIX readers of L1Layout::kScratchMatrix before MTE2 reuses it.
        SetFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
        WaitFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            auto residual = L1(lane, L1Layout::kScratchMatrix);
            InitConstValue(residual.template ReinterpretCast<uint32_t>(),
                           InitConstValueParams<uint32_t>(
                               1, Shape::kTileMatrixElems * sizeof(InputT) / Shape::kDataBlockBytes, 0, 0U));
            PipeBarrier<PIPE_MTE2>();
            const int64_t offset =
                HeadMajorOffset(args_.tiling, work_, work_.head[lane], args_.tiling.valueHeadNum, Shape::kHeadDim);
            GlobalTensor<InputT> residualGm;
            residualGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.u) + offset);
            CopyNdToNz(residual, residualGm, work_.rows, Shape::kHeadDim);
        }
        WaitCopiesReady();
    }

    __aicore__ inline void PreloadWYOperands(uint32_t lane)
    {
        const uint32_t paddedM = ((work_.rows + 15) / 16) * 16;
        auto matA = l0a_.Get<InputT>()[lane * 8192];
        auto matB = l0b_.Get<InputT>()[lane * 16384];
        WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
        LoadMatrixA(matA, L1(lane, L1Layout::kInverseMatrix), paddedM, paddedM);
        LoadMatrixBTransposed(matB, L1(lane, L1Layout::kRhsK), Shape::kHeadDim, paddedM, Shape::kHeadDim);
        LoadMatrixBTransposed(matB[8192], L1(lane, L1Layout::kRhsV), Shape::kHeadDim, paddedM, Shape::kHeadDim);
        WaitLoadsReady();
    }

    // Stage 1 (sync-free): Banded raw Gram products in FP32 for each active value-head lane.
    // Formula per 16-row band b:
    //   S^{qk}_b = Q^+_b (K^-_b)^T,  S^{kk}_b = K^+_b (K^-_b)^T  -> workspace[kRawScore]
    __aicore__ inline void StageComputeRawBandScores()
    {
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(laneFree_[lane]);
            const int64_t base = WorkspaceLaneOffset(core_, slot_, lane);
            GlobalTensor<InputT> payload;
            payload.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + base));
            const uint32_t bands = (work_.rows + Shape::kBandRows - 1) / Shape::kBandRows;
            const uint32_t paddedRows = bands * Shape::kBandRows;
            CopyNdToNz(L1(lane), payload, paddedRows, Shape::kHeadDim);
            CopyNdToNz(L1(lane, WorkspaceLayout::kKPlusOffset), payload[8192], paddedRows, Shape::kHeadDim);
            for (uint32_t band = 0; band < bands; ++band) {
                const uint32_t kMinusOffset = WorkspaceLayout::KMinusBandOffset(band);
                const uint32_t prefixRows = Shape::kBandRows * (band + 1);
                CopyNdToNz(L1(lane, kMinusOffset), payload[kMinusOffset / 2], prefixRows, Shape::kHeadDim, prefixRows);
            }
            WaitCopiesReady();

            auto matA = l0a_.Get<InputT>();
            auto matB = l0b_.Get<InputT>();
            auto matC = l0c_.Get<float>();
            for (uint32_t band = 0; band < bands; ++band) {
                WaitFlag<HardEvent::M_MTE1>(abFree_[0]);
                LoadData2DParams loadQ{};
                loadQ.repeatTimes = Shape::kLoadQRepeatTimes;
                loadQ.srcStride = Shape::kLoadQSrcStride;
                LoadData(matA, L1(lane)[band * (Shape::kFractalSize * Shape::kFractalSize)], loadQ);
                LoadData(matA[Shape::kBandRows * Shape::kHeadDim],
                         L1(lane, WorkspaceLayout::kKPlusOffset)[band * (Shape::kFractalSize * Shape::kFractalSize)],
                         loadQ);
                LoadData2DParams loadK{};
                loadK.repeatTimes = Shape::kLoadQRepeatTimes * (band + 1);
                loadK.srcStride = 1;
                LoadData(matB, L1(lane, WorkspaceLayout::KMinusBandOffset(band)), loadK);
                WaitLoadsReady();

                WaitFlag<HardEvent::FIX_M>(cFree_);
                MmadParams mm{};
                mm.m = Shape::kStackedGramRows;
                mm.n = Shape::kBandRows * (band + 1);
                mm.k = Shape::kHeadDim;
                mm.cmatrixInitVal = true;
                Mmad(matC, matA, matB, mm);
                SetFlag<HardEvent::M_MTE1>(abFree_[0]);
                WaitMatrixReady();

                auto fixParams = FixpipeParamsV220(Shape::kBandRows * (band + 1), 32, 32, Shape::kChunkRows, false);
                fixParams.quantPre = QuantMode_t::NoQuant;
                GlobalTensor<float> rawScoreGm;
                rawScoreGm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(args_.workspace + base + WorkspaceLayout::kRawScore) + band * 2048);
                Fixpipe<float, float, CFG_ROW_MAJOR>(rawScoreGm, matC, fixParams);
                SetFlag<HardEvent::FIX_M>(cFree_);
            }
        }
        // Release L1 score payload banks before StagePreloadRhsToL1 overwrites them.
        SetFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
    }

    // Stage 2 (sync-free): Preload WY right-hand-side matrices R^K and R^{V,hi} into L1.
    // Overlaps DMA with Vector's diagonal triangular solve.
    __aicore__ inline void StagePreloadRhsToL1()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(scoreReleased_);
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            GlobalTensor<InputT> source;
            source.SetGlobalBuffer(
                reinterpret_cast<__gm__ InputT*>(args_.workspace + WorkspaceLaneOffset(core_, slot_, lane)));
            CopyNdToNz(L1(lane, L1Layout::kRhsK), source[WorkspaceLayout::kRhsK / 2], Shape::kChunkRows,
                       Shape::kHeadDim);
            CopyNdToNz(L1(lane, L1Layout::kRhsV), source[WorkspaceLayout::kRhsV / 2], Shape::kChunkRows,
                       Shape::kHeadDim);
        }
    }

    // Stage 3 (sync-free): Load diagonal inverse X = diag(X00, X11) and lower block L10;
    // when Gate != 0 and rows > 32, merge the off-diagonal 32x32 Schur block:
    //   T = X11 * L10,  X10 = T * X00  (L10 already carries the -beta sign) -> Akk[32:rows, 0:32]
    __aicore__ inline void StageMergeBlockInverse()
    {
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            GlobalTensor<InputT> source;
            source.SetGlobalBuffer(
                reinterpret_cast<__gm__ InputT*>(args_.workspace + WorkspaceLaneOffset(core_, slot_, lane)));
            if constexpr (Gate != 0) {
                CopyNdToNz(L1(lane, L1Layout::kLowerMatrix), source[WorkspaceLayout::kLowerMatrix / 2],
                           Shape::kChunkRows, Shape::kChunkRows);
            }
            CopyNdToNz(L1(lane, L1Layout::kInverseMatrix), source[WorkspaceLayout::kPayload / 2], Shape::kChunkRows,
                       Shape::kChunkRows);
        }
        WaitCopiesReady();
        if constexpr (Gate != 0) {
            if (work_.rows > Shape::kHalfChunkRows) {
                ComputeBlockProductPair<Shape::kHalfChunkRows>(
                    L1Layout::kInverseMatrix, L1Layout::kLowerMatrix, L1Layout::kScratchMatrix, Shape::kHalfChunkRows,
                    Shape::kHalfChunkRows, Shape::kHalfChunkRows, 0, Shape::kHalfChunkRows, 0, false);
                ComputeBlockProductPair<Shape::kHalfChunkRows>(L1Layout::kScratchMatrix, L1Layout::kInverseMatrix,
                                                               L1Layout::kInverseMatrix, Shape::kHalfChunkRows, 0, 0, 0,
                                                               Shape::kHalfChunkRows, 0, true);
            }
        }
    }

    // Stage 4 (sync-free): Compute WY factors W and U with BF16 high/low residual accumulation in FP32 L0C:
    //   W = Akk * R^K
    //   U = Akk * R^{V,hi} + Akk * R^{V,lo}
    __aicore__ inline void StageComputeWYFactors()
    {
        const uint32_t paddedM = ((work_.rows + 15) / 16) * 16;
        PreloadValueResidualToL1();
        PreloadWYOperands(0);
        for (uint32_t lane = 0; lane < Shape::kLanesPerGroup; ++lane) {
            if (!work_.active[lane]) {
                continue;
            }
            auto matA = l0a_.Get<InputT>()[lane * 8192];
            auto matB = l0b_.Get<InputT>()[lane * 16384];
            auto matC = l0c_.Get<float>();
            WaitFlag<HardEvent::FIX_M>(cFree_);
            MmadParams mm{};
            mm.m = paddedM;
            mm.n = Shape::kHeadDim;
            mm.k = paddedM;
            mm.cmatrixInitVal = true;
            Mmad(matC, matA, matB, mm);
            Mmad(matC[8192], matA, matB[8192], mm);
            // Retire W and U_hi before reusing L0B for the value residual R^{V,lo}.
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            WaitFlag<HardEvent::M_MTE1>(abFree_[lane]);
            LoadMatrixBTransposed(matB, L1(lane, L1Layout::kScratchMatrix), Shape::kHeadDim, paddedM, Shape::kHeadDim);
            SetFlag<HardEvent::MTE1_MTE2>(laneFree_[lane]);
            WaitLoadsReady();
            mm.cmatrixInitVal = false;
            // Small C matrices require an explicit L0C read-after-write barrier.
            if ((paddedM / Shape::kFractalSize) * (Shape::kHeadDim / Shape::kFractalSize) <
                Shape::kL0cRawBarrierMinFractals) {
                PipeBarrier<PIPE_M>();
            }
            Mmad(matC[8192], matA, matB, mm);
            SetFlag<HardEvent::M_MTE1>(abFree_[lane]);
            // Overlap lane 1 operand load with lane 0 MAC drain.
            if (lane == 0 && work_.active[1]) {
                PreloadWYOperands(1);
            }
            WaitMatrixReady();
            auto fixParams = FixpipeParamsV220(Shape::kHeadDim, work_.rows, paddedM, Shape::kHeadDim, false);
            fixParams.quantPre = kOutputQuantMode;
            const int64_t offset =
                HeadMajorOffset(args_.tiling, work_, work_.head[lane], args_.tiling.valueHeadNum, Shape::kHeadDim);
            GlobalTensor<InputT> wGm;
            wGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.w) + offset);
            GlobalTensor<InputT> uGm;
            uGm.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.u) + offset);
            Fixpipe<InputT, float, CFG_ROW_MAJOR>(wGm, matC, fixParams);
            Fixpipe<InputT, float, CFG_ROW_MAJOR>(uGm, matC[8192], fixParams);
            SetFlag<HardEvent::FIX_M>(cFree_);
        }
    }

public:
    __aicore__ inline explicit ChunkKdaFwdPrepareCube(const PrepareKernelArgs& args)
        : args_(args)
    {}

    __aicore__ inline void Init(TPipe* pipe)
    {
        pipe_ = pipe;
        core_ = GetBlockIdx();
        pipe_->InitBuffer(l1_, L1Layout::kTotalBytes);
        pipe_->InitBuffer(l0a_, 0x10000);
        pipe_->InitBuffer(l0b_, 0x10000);
        pipe_->InitBuffer(l0c_, 0x10000);
        copyReady_ = pipe_->AllocEventID<HardEvent::MTE2_MTE1>();
        loadReady_ = pipe_->AllocEventID<HardEvent::MTE1_M>();
        matrixReady_ = pipe_->AllocEventID<HardEvent::M_FIX>();
        cFree_ = pipe_->AllocEventID<HardEvent::FIX_M>();
        l1Ready_ = pipe_->AllocEventID<HardEvent::FIX_MTE1>();
        scoreReleased_ = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
        for (uint32_t i = 0; i < Shape::kLanesPerGroup; ++i) {
            abFree_[i] = pipe_->AllocEventID<HardEvent::M_MTE1>();
            laneFree_[i] = pipe_->AllocEventID<HardEvent::MTE1_MTE2>();
            SetFlag<HardEvent::M_MTE1>(abFree_[i]);
            SetFlag<HardEvent::MTE1_MTE2>(laneFree_[i]);
        }
        SetFlag<HardEvent::FIX_M>(cFree_);
    }

    __aicore__ inline void Process()
    {
        if (core_ >= args_.tiling.usedCoreNum) {
            return;
        }
        CrossCoreSetFlag<SyncProtocol::kMode, PIPE_FIX>(SyncProtocol::kSlotReusableBase);
        CrossCoreSetFlag<SyncProtocol::kMode, PIPE_FIX>(SyncProtocol::kSlotReusableBase + 1);
        uint32_t generation = 0;
        const uint64_t totalJobs = TotalWorkItems(args_.tiling);
        for (uint64_t job = core_; job < totalJobs; job += args_.tiling.usedCoreNum, ++generation) {
            slot_ = generation & 1U;
            work_ = DecodeWorkItem(args_, job);

            CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE2>(SyncProtocol::kScorePayloadReadyBase + slot_);
            if (work_.rows != 0) {
                StageComputeRawBandScores();
            }
            CrossCoreSetFlag<SyncProtocol::kMode, PIPE_FIX>(SyncProtocol::kRawScoreReadyBase + slot_);

            CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE2>(SyncProtocol::kRhsReadyBase + slot_);
            if (work_.rows != 0) {
                StagePreloadRhsToL1();
            }

            CrossCoreWaitFlag<SyncProtocol::kMode, PIPE_MTE2>(SyncProtocol::kTriangularSystemReadyBase + slot_);
            if (work_.rows != 0) {
                StageMergeBlockInverse();
                StageComputeWYFactors();
            }
            CrossCoreSetFlag<SyncProtocol::kMode, PIPE_FIX>(SyncProtocol::kSlotReusableBase + slot_);
        }
        WaitFlag<HardEvent::FIX_M>(cFree_);
        for (uint32_t i = 0; i < Shape::kLanesPerGroup; ++i) {
            WaitFlag<HardEvent::M_MTE1>(abFree_[i]);
            WaitFlag<HardEvent::MTE1_MTE2>(laneFree_[i]);
            pipe_->ReleaseEventID<HardEvent::M_MTE1>(abFree_[i]);
            pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(laneFree_[i]);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_MTE1>(copyReady_);
        pipe_->ReleaseEventID<HardEvent::MTE1_M>(loadReady_);
        pipe_->ReleaseEventID<HardEvent::M_FIX>(matrixReady_);
        pipe_->ReleaseEventID<HardEvent::FIX_M>(cFree_);
        pipe_->ReleaseEventID<HardEvent::FIX_MTE1>(l1Ready_);
        pipe_->ReleaseEventID<HardEvent::MTE1_MTE2>(scoreReleased_);
    }
};

template <uint32_t Gate, class GateT, class BetaT>
__aicore__ inline void RunPrepare64(const PrepareKernelArgs& args, TPipe& pipe)
{
    if ASCEND_IS_AIV {
        ChunkKdaFwdPrepareVec<Gate, GateT, BetaT> vec(args);
        vec.Init(&pipe);
        vec.Process();
    }
    if ASCEND_IS_AIC {
        ChunkKdaFwdPrepareCube<Gate> cube(args);
        cube.Init(&pipe);
        cube.Process();
    }
}
} // namespace KdaPrepare::Arch22
