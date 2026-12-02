/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MHC_PRE_BACKWARD_SCHEDULE_FP32_WAVE_H
#define MHC_PRE_BACKWARD_SCHEDULE_FP32_WAVE_H

namespace MhcPreBackward {

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::PreProcessBsWave(LocalTensor<P>& output, uint64_t begin,
                                                                              uint64_t end, uint32_t scratchOffset)
{
    // 该点积计算期间，V0 后续融合的临时数据尚未使用。
    // 将 X 暂存到所有 hPreGrad 行之后，并将 grad 保存在 input0 槽位。
    // C0 结果区（64~192 KiB）始终保持独立。
    const uint32_t hPreGradElements =
        MhcPreBackwardUtils::CeilAlign(static_cast<uint32_t>(end - begin) * N_, uint32_t(CEIL_ALIGN_DEFAULT));
    const uint32_t rawXOffset = scratchOffset + hPreGradElements * sizeof(P);
    const uint32_t heads = Min(N_, (v0v1ScratchBytes_ - rawXOffset) / uint32_t(sizeof(T)) / D_);
    const bool splitFourthHead = !USE_HF32 && N_ == 4U && heads == 3U && D_ * sizeof(T) <= v0XQueueBytes_;
    auto x = fp32TBuf_.GetWithOffset<T>(heads * D_, rawXOffset);
    DataCopyParams params;
    params.blockCount = 1;
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadParams pad;
    pad.isPad = false;
    if (N_ == 4U && heads == N_) {
        auto gradParams = params;
        gradParams.blockLen = D_ * sizeof(T);
        params.blockLen = heads * D_ * sizeof(T);
        LocalTensor<T> pendingGrad;
        vecInQueue0_.AllocTensor<T>(pendingGrad);
        DataCopyPad(pendingGrad, gradHInGm_[begin * D_], gradParams, pad);
        vecInQueue0_.EnQue(pendingGrad);
        for (uint64_t row = begin; row < end; ++row) {
            auto grad = pendingGrad;
            vecInQueue0_.DeQue<T>(grad);
            // 复用x缓冲前，确保前序MTE2写入完成。
            PipeBarrier<PIPE_MTE2>();
            DataCopyPad(x, xGm_[row * nD_], params, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            if (row + 1U < end) {
                // 下一行梯度使用另一槽，与当前行点积并行。
                vecInQueue0_.AllocTensor<T>(pendingGrad);
                DataCopyPad(pendingGrad, gradHInGm_[(row + 1U) * D_], gradParams, pad);
                vecInQueue0_.EnQue(pendingGrad);
            }
            VFDoPreProcessV0RowsN4((__ubuf__ P*)output.GetPhyAddr(), (__ubuf__ T*)x.GetPhyAddr(),
                                   (__ubuf__ T*)grad.GetPhyAddr(), 1U, D_, static_cast<uint32_t>(row - begin));
            SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
            vecInQueue0_.FreeTensor(grad);
        }
        return;
    }
    for (uint64_t row = begin; row < end; ++row) {
        LocalTensor<T> grad;
        vecInQueue0_.AllocTensor<T>(grad);
        params.blockLen = D_ * sizeof(T);
        DataCopyPad(grad, gradHInGm_[row * D_], params, pad);
        vecInQueue0_.EnQue(grad);
        vecInQueue0_.DeQue<T>(grad);
        if (splitFourthHead) {
            LocalTensor<T> fourthHead;
            vecInQueue0_.AllocTensor<T>(fourthHead);
            DataCopyPad(fourthHead, xGm_[row * nD_ + heads * D_], params, pad);
            params.blockLen = heads * D_ * sizeof(T);
            DataCopyPad(x, xGm_[row * nD_], params, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            VFDoPreProcessV0RowsN4<3U>((__ubuf__ P*)output.GetPhyAddr(), (__ubuf__ T*)x.GetPhyAddr(),
                                       (__ubuf__ T*)grad.GetPhyAddr(), 1U, D_, static_cast<uint32_t>(row - begin),
                                       (__ubuf__ T*)fourthHead.GetPhyAddr());
            SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
            vecInQueue0_.FreeTensor(fourthHead);
            vecInQueue0_.FreeTensor(grad);
            continue;
        }
        for (uint32_t head = 0; head < N_; head += heads) {
            const uint32_t count = Min(heads, N_ - head);
            params.blockLen = count * D_ * sizeof(T);
            DataCopyPad(x, xGm_[row * nD_ + head * D_], params, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            VFDoPreProcessV0((__ubuf__ P*)output.GetPhyAddr(), (__ubuf__ T*)x.GetPhyAddr(),
                             (__ubuf__ T*)grad.GetPhyAddr(), count, D_, row, head, begin);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
        }
        vecInQueue0_.FreeTensor(grad);
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::QueueBsWaveReady()
{
    // 此处仅在MTE2排队；标量可见性和AIV确认留到实际使用系数的wave开始时处理。
    CrossCoreWaitFlag<4, PIPE_MTE2>(BS_WAVE_READY_FLAG);
    CrossCoreWaitFlag<4, PIPE_MTE2>(BS_WAVE_READY_FLAG + AIV_SECOND_FLAG_OFFSET);
    CrossCoreSetFlag<0, PIPE_MTE2>(BS_WAVE_COLLECT_FLAG);
    CrossCoreWaitFlag<0, PIPE_MTE2>(BS_WAVE_COLLECT_FLAG);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::NotifyBsWaveReady()
{
    // MTE3通知前已排队的系数写入均随此事件发布。
    CrossCoreSetFlag<4, PIPE_MTE3>(BS_WAVE_READY_FLAG);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::WaitBsWaveAck()
{
    CrossCoreWaitFlag<4, PIPE_S>(BS_WAVE_ACK_FLAG);
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::PublishBsWaveAndWaitAck()
{
    NotifyBsWaveReady();
    WaitBsWaveAck();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProduceBsWave(uint32_t wave)
{
    for (uint32_t row = 0U; row < BS_BLOCK_SIZE / vecCoreNum_; row += vecDealChunk_) {
        ProduceBsWaveRows(wave, row);
    }
    PublishBsWaveAndWaitAck();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProduceBsWaveRows(uint32_t wave, uint32_t row)
{
    const uint32_t rowsPerProducer = BS_BLOCK_SIZE / vecCoreNum_;
    const uint64_t start = static_cast<uint64_t>(wave) * BS_BLOCK_SIZE + blockIdx_ * rowsPerProducer + row;
    if (start >= totalLength_) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    prologueWaveIndex_ = wave * rowsPerProducer + row;
    usedVecCoreNum_ = vecCoreNum_;
    dealStartBS_ = start;
    dealEndBS_ = Min(start + vecDealChunk_, totalLength_);
    ProcessV0Main();
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessBsWave4FP32(uint64_t bsStart)
{
    const uint32_t nextWave = static_cast<uint32_t>(bsStart / BS_BLOCK_SIZE) + 1U;
    const bool produceNext = bsStart + BS_BLOCK_SIZE < totalLength_;
    if (blockIdx_ >= NUMBER_TWO * v1UsedCubeCoreNum_) {
        if (produceNext) {
            ProduceBsWave(nextWave);
        }
        return;
    }
    const uint32_t vecIdx = blockIdx_ % NUMBER_TWO;
    const uint32_t bsRows = static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_ - bsStart));
    uint32_t producedRows = 0U;
    bool readyNotified = false;
    const uint32_t rowsPerProducer = BS_BLOCK_SIZE / vecCoreNum_;
    const uint32_t tiles = CeilDiv(dealEndND_ - dealStartND_, uint32_t(ND_BLOCK_SIZE));
    const uint32_t rowsPerTick = CeilDiv(rowsPerProducer, tiles > 1U ? tiles - 1U : 1U);
    const bool spaceProducerTicks = withGamma_ && tiles >= 5U && (dealEndND_ - dealStartND_) % ND_BLOCK_SIZE == 0U &&
                                    rowsPerProducer == 2U * vecDealChunk_ && rowsPerTick <= vecDealChunk_;

    uint32_t coefficientCols = 0U;
    for (uint32_t ndBase = dealStartND_; ndBase < dealEndND_; ndBase += ND_BLOCK_SIZE) {
        const uint32_t ndSize = Min(ND_BLOCK_SIZE, dealEndND_ - ndBase);
        LocalTensor<P> sum;
        const uint32_t gammaStateElems = NUMBER_TWO * ndSize;
        if (withGamma_) {
            sum = vecOutQueueSmall_.AllocTensor<P>();
            if (bsStart != 0U) {
                auto previous = vecInQueue1_.AllocTensor<P>();
                const DataCopyExtParams stateCopy{1U, static_cast<uint32_t>(gammaStateElems * sizeof(P)), 0U, 0U, 0U};
                const DataCopyPadExtParams<P> pad{};
                DataCopyPad(previous, workSpaceGm_[workspaceBuf_.GetGammaWaveStateOffset(vecIdx, ndBase, nD_)],
                            stateCopy, pad);
                vecInQueue1_.EnQue(previous);
                previous = vecInQueue1_.DeQue<P>();
                // 跨 wave 恢复保留原 FP32 加零语义。
                Adds(sum, previous, ZERO, gammaStateElems);
                PipeBarrier<PIPE_V>();
                vecInQueue1_.FreeTensor(previous);
            }
        }
        // 临时系数偏移依赖64/128列布局；独立常驻系数区不受列宽影响。
        const bool reuseRowCoefficients = coefficientCols != 0U && (keepWaveCoefficients_ || coefficientCols == ndSize);
        ProcessV2(ndBase, ndSize, bsStart, bsRows, sum, reuseRowCoefficients);
        coefficientCols = ndSize;
        if (withGamma_) {
            vecOutQueueSmall_.EnQue(sum);
            sum = vecOutQueueSmall_.DeQue<P>();
            DataCopyExtParams params;
            params.blockCount = 1;
            params.srcStride = 0;
            params.dstStride = 0;
            params.blockLen = gammaStateElems * sizeof(P);
            auto partial = workSpaceGm_[workspaceBuf_.GetGammaWaveStateOffset(vecIdx, ndBase, nD_)];
            DataCopyPad(partial, sum, params);
            PipeBarrier<PIPE_MTE3>();
            vecOutQueueSmall_.FreeTensor(sum);
        }

        if (produceNext && !(spaceProducerTicks && ndBase - dealStartND_ == ND_BLOCK_SIZE)) {
            for (uint32_t row = 0U; row < rowsPerTick && producedRows < rowsPerProducer; row += vecDealChunk_) {
                ProduceBsWaveRows(nextWave, producedRows);
                producedRows += vecDealChunk_;
                // 专用系数区在穿插的 V0/V1 期间持续有效，下一 wave 首块重新加载。
                if (!keepWaveCoefficients_) {
                    coefficientCols = 0U;
                }
            }
            if (!readyNotified && producedRows >= rowsPerProducer) {
                // 下一wave输入就绪时当前V2可能未结束；先发布就绪，当前V2全部完成后再等确认。
                NotifyBsWaveReady();
                readyNotified = true;
            }
        }
    }
    if (produceNext) {
        while (producedRows < rowsPerProducer) {
            ProduceBsWaveRows(nextWave, producedRows);
            producedRows += vecDealChunk_;
        }
        if (!readyNotified) {
            NotifyBsWaveReady();
        }
        WaitBsWaveAck();
    }
}

template <class T, class P, bool USE_HF32>
__aicore__ inline void MhcPreBackwardKernel<T, P, USE_HF32>::ProcessBsWave()
{
    const uint32_t waves = static_cast<uint32_t>(CeilDiv(totalLength_, uint64_t(BS_BLOCK_SIZE)));
    const bool reduceBeforeCubeDrain = UseResidualGroups() && !UsePhiPartials();
    if ASCEND_IS_AIV {
        const uint32_t rowsPerProducer = BS_BLOCK_SIZE / vecCoreNum_;
        const uint32_t tailRows = static_cast<uint32_t>(totalLength_ % BS_BLOCK_SIZE);
        const uint32_t producerOffset = blockIdx_ * rowsPerProducer;
        const uint32_t validTailRows = tailRows > producerOffset ? Min(tailRows - producerOffset, rowsPerProducer) : 0U;
        waveProducerRows_ = totalLength_ / BS_BLOCK_SIZE * rowsPerProducer + validTailRows;
        waveAlphaPre_ = alphaGm_.GetValue(0);
        waveAlphaPost_ = alphaGm_.GetValue(1);
        waveAlphaComb_ = alphaGm_.GetValue(2);
        if (blockIdx_ < NUMBER_TWO * v1UsedCubeCoreNum_) {
            for (uint32_t slot = 0; slot < C0_UB_SLOT_COUNT; ++slot) {
                CrossCoreSetFlag<4, PIPE_V>(C0UbFreeFlag(slot));
            }
        }
        ProduceBsWave(0U);
        for (uint32_t wave = 0; wave < waves; ++wave) {
            ProcessBsWave4FP32(static_cast<uint64_t>(wave) * BS_BLOCK_SIZE);
        }
        if (blockIdx_ < NUMBER_TWO * v1UsedCubeCoreNum_) {
            for (uint32_t slice = 0; slice < C1_L1_SLICE_COUNT; ++slice) {
                CrossCoreWaitFlag<4, PIPE_MTE3>(slice);
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (reduceBeforeCubeDrain) {
            ProcessResidualGroupPartial();
        }
    }
    if ASCEND_IS_AIC {
        const bool active = blockIdx_ < v1UsedCubeCoreNum_;
        if (active) {
            for (uint32_t slice = 0; slice < C1_L1_SLICE_COUNT; ++slice) {
                C1PublishSliceFree<PIPE_MTE1>(slice);
            }
        }
        bool waveReadyQueued = false;
        for (uint32_t wave = 0; wave < waves; ++wave) {
            if (!waveReadyQueued) {
                QueueBsWaveReady();
            }
            waveReadyQueued = false;
            // 将全 AIC 收集结果交给 Scalar，再向 AIV 发布全部系数写入的可见性。
            SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
            CrossCoreSetFlag<4, PIPE_S>(BS_WAVE_ACK_FLAG);
            CrossCoreSetFlag<4, PIPE_S>(BS_WAVE_ACK_FLAG + AIV_SECOND_FLAG_OFFSET);
            if (!active) {
                continue;
            }
            const uint64_t bs = static_cast<uint64_t>(wave) * BS_BLOCK_SIZE;
            const uint32_t rows = static_cast<uint32_t>(Min(uint64_t(BS_BLOCK_SIZE), totalLength_ - bs));
            ProcessC0(dealStartND_, Min(ND_BLOCK_SIZE, dealEndND_ - dealStartND_), bs, rows);

            for (uint32_t nd = dealStartND_; nd < dealEndND_; nd += ND_BLOCK_SIZE) {
                if (nd + ND_BLOCK_SIZE < dealEndND_) {
                    const uint32_t next = nd + ND_BLOCK_SIZE;
                    ProcessC0(next, Min(ND_BLOCK_SIZE, dealEndND_ - next), bs, rows);
                }
                if (wave + 1U < waves && nd + ND_BLOCK_SIZE >= dealEndND_ &&
                    cubeCompute_.HasCachedHmixGrad(workSpaceGm_[workspaceBuf_.GetHMixGradOffset(bs)])) {
                    // 后续C1输入不再使用MTE2，可在末段MTE1、MMAD和Fixpipe排空时收取下一wave就绪事件。
                    QueueBsWaveReady();
                    waveReadyQueued = true;
                }
                ProcessC1(nd, Min(ND_BLOCK_SIZE, dealEndND_ - nd), bs, rows);
            }
        }
        if (active) {
            for (uint32_t slot = 0; slot < C0_UB_SLOT_COUNT; ++slot) {
                C0WaitFreeSlot<PIPE_FIX>(slot);
            }
        }
        cubeCompute_.End();
        PipeBarrier<PIPE_ALL>();
    }
    SyncAll<false>();
    if ASCEND_IS_AIV {
        if (UsePhiPartials()) {
            MergePhiPartials();
        }
        if (withGamma_) {
            MergeGammaPartials();
        }
    }
    if (UseResidualGroups() && !reduceBeforeCubeDrain) {
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if ASCEND_IS_AIV {
            ProcessResidualGroupPartial();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
    } else if (N_ != 4U) {
        PrepareAlphaResDualPartials(!UsePhiPartials());
    }
    if ASCEND_IS_AIV {
        if (blockIdx_ == GetBlockNum() - 1U) {
            ProcessV3();
        }
    }
}

} // namespace MhcPreBackward

#endif // MHC_PRE_BACKWARD_SCHEDULE_FP32_WAVE_H
