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

#include "kernel_operator.h"

namespace Apace {
// Materialize [rank, row, bytesPerRank] as [row, rank, bytesPerRank].
// FP4 uses packed bytes unchanged; the caller converts logical K to bytes once.
// No HCCL or cross-core operations: all workers must be notified before CopyTile.
class AllToAllPermute {
public:
    __aicore__ inline void Init(GM_ADDR rawInput, GM_ADDR output, uint64_t rows, uint32_t ranks, uint64_t bytesPerRank,
                                uint32_t workerId, uint32_t workerCount, AscendC::TPipe* pipe)
    {
        // The caller provides valid buffers and a MIX_AIC_1_2 worker assignment.
        rows_ = rows;
        ranks_ = ranks;
        bytesPerRank_ = bytesPerRank;
        workerId_ = workerId;
        workerCount_ = workerCount;
        bufferBytes_ = AscendC::GetRuntimeUBSize();
        chunkCount_ = (bytesPerRank - 1) / bufferBytes_ + 1;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(rawInput));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
        pipe_ = pipe;
        pipe_->InitBuffer(buffer_, bufferBytes_);
        inputReady_ = pipe_->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
        bufferFree_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
        tileDone_ = pipe_->AllocEventID<AscendC::HardEvent::MTE3_S>();
    }

    __aicore__ inline void CopyTile(uint64_t rowStart, uint64_t rowCount)
    {
        uint64_t rowsPerBatch = 1;
        int64_t dstStride = 0;
        if (chunkCount_ == 1 && bytesPerRank_ % AscendC::ONE_BLK_SIZE == 0) {
            constexpr uint64_t DATA_COPY_MAX_BLOCK_COUNT = 4095U;
            const uint64_t bufferRows = bufferBytes_ / bytesPerRank_;
            const uint64_t maxRows = bufferRows < DATA_COPY_MAX_BLOCK_COUNT ? bufferRows : DATA_COPY_MAX_BLOCK_COUNT;
            // Keep enough batches in this communication tile for all AIV workers.
            const uint64_t workersPerRank = (static_cast<uint64_t>(workerCount_) + ranks_ - 1) / ranks_;
            const uint64_t rowsPerWorker = rowCount / workersPerRank;
            if (rowsPerWorker > 1 && maxRows > 1) {
                rowsPerBatch = rowsPerWorker < maxRows ? rowsPerWorker : maxRows;
                dstStride = static_cast<int64_t>((ranks_ - 1) * bytesPerRank_);
            }
        }

        const uint64_t rowBatches = (rowCount + rowsPerBatch - 1) / rowsPerBatch;
        const uint64_t taskCount = rowBatches * ranks_ * chunkCount_;
        auto local = buffer_.Get<uint8_t>();
        for (uint64_t task = workerId_; task < taskCount; task += workerCount_) {
            const uint64_t chunk = task % chunkCount_;
            const uint64_t segment = task / chunkCount_;
            const uint64_t rank = segment % ranks_;
            const uint64_t rowOffset = (segment / ranks_) * rowsPerBatch;
            const uint64_t row = rowStart + rowOffset;
            const uint64_t remainingRows = rowCount - rowOffset;
            const uint16_t batchRows =
                static_cast<uint16_t>(remainingRows < rowsPerBatch ? remainingRows : rowsPerBatch);
            const uint64_t byteStart = chunk * bufferBytes_;
            const uint64_t remaining = bytesPerRank_ - byteStart;
            const uint32_t count = static_cast<uint32_t>(remaining < bufferBytes_ ? remaining : bufferBytes_);
            // Source rank stride is the complete M, including when this is a short tail tile.
            const uint64_t src = (rank * rows_ + row) * bytesPerRank_ + byteStart;
            const uint64_t dst = (row * ranks_ + rank) * bytesPerRank_ + byteStart;
            // A batch reads consecutive rows of one rank and writes them at the output row stride.
            AscendC::DataCopyExtParams copyInParams(1, count * batchRows, 0, 0, 0);
            AscendC::DataCopyPadExtParams<uint8_t> padParams{true, 0, 0, static_cast<uint8_t>(0)};
            AscendC::DataCopyPad<uint8_t>(local, input_[src], copyInParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(inputReady_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(inputReady_);
            AscendC::DataCopyExtParams copyOutParams(batchRows, count, 0, dstStride, 0);
            AscendC::DataCopyPad<uint8_t>(output_[dst], local, copyOutParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(bufferFree_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(bufferFree_);
        }
        // A DMA-to-DMA wait alone does not block the scalar loop. Drain MTE3 before
        // returning to the notification/ACK protocol and before releasing events.
        if (workerId_ < taskCount) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(tileDone_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(tileDone_);
        }
    }

    __aicore__ inline void Finish()
    {
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_MTE3>(inputReady_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(bufferFree_);
        pipe_->ReleaseEventID<AscendC::HardEvent::MTE3_S>(tileDone_);
    }

private:
    AscendC::GlobalTensor<uint8_t> input_;
    AscendC::GlobalTensor<uint8_t> output_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_;
    AscendC::TPipe* pipe_{nullptr};
    AscendC::TEventID inputReady_{};
    AscendC::TEventID bufferFree_{};
    AscendC::TEventID tileDone_{};
    uint64_t rows_{0};
    uint64_t bytesPerRank_{0};
    uint64_t chunkCount_{0};
    uint32_t bufferBytes_{0};
    uint32_t ranks_{0};
    uint32_t workerId_{0};
    uint32_t workerCount_{0};
};
} // namespace Apace
