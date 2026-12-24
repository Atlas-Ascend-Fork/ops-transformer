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
 * \file qsag_cube_engine.h
 * \brief AIC side of arch22 QSAG: L1/L0 buffers and the three gradient matmuls.
 */
#ifndef ATTENTION_QSAG_CUBE_ENGINE_ARCH22_H
#define ATTENTION_QSAG_CUBE_ENGINE_ARCH22_H

#include "qsag_common_arch22.h"

namespace QSAG {

template <typename T, typename Tiling, bool deterministic>
class CubeEngine {
public:
    __aicore__ inline void Init(TPipe* pipe, const QsagParams& params)
    {
        // Q/K keep their complete padded QK width. dOut keeps the complete padded V width,
        // while selected V streams through L1 a D slice at a time.
        const uint32_t queryElements = params.groupCapacity * params.headDimAligned;
        const uint32_t dOutElements = params.groupCapacity * params.valueDimAligned;
        const uint32_t keyElements = params.kvTileSize * params.headDimAligned;
        const uint32_t valueElements = params.kvTileSize * params.dCache;
        const uint32_t probabilityElements =
            params.groupCapacity * params.kvTileSize * (params.splitProbability ? 2 : 1);
        const uint32_t probabilitySlots = params.splitProbability ? 1 : SLOT_COUNT;
        const uint32_t l1Elements = params.queryBufferSlots * (queryElements + dOutElements) +
                                    SLOT_COUNT * (keyElements + valueElements) +
                                    probabilitySlots * 2 * probabilityElements;
        pipe->InitBuffer(l1Buffer_, l1Elements * sizeof(T));
        uint32_t offset = 0;
        for (uint32_t slot = 0; slot < params.queryBufferSlots; ++slot) {
            queryL1_[slot] = TakeL1(queryElements, offset);
            dOutL1_[slot] = TakeL1(dOutElements, offset);
        }
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            keyL1_[slot] = TakeL1(keyElements, offset);
            valueL1_[slot] = TakeL1(valueElements, offset);
        }
        for (uint32_t slot = 0; slot < probabilitySlots; ++slot) {
            probabilityL1_[slot] = TakeL1(probabilityElements, offset);
            dsProbabilityL1_[slot] = TakeL1(probabilityElements, offset);
        }
        // Q/dO 有效行固定；padding 行只需初始化一次，后续 ND2NZ 不覆盖这些行。
        InitConstValueParams<T> zeroParams{1, static_cast<uint16_t>(queryElements * sizeof(T) / BLOCK_BYTES), 0,
                                           static_cast<T>(0)};
        for (uint32_t slot = 0; slot < params.queryBufferSlots; ++slot) {
            InitConstValue(queryL1_[slot], zeroParams);
            InitConstValueParams<T> zeroDOutParams{1, static_cast<uint16_t>(dOutElements * sizeof(T) / BLOCK_BYTES), 0,
                                                   static_cast<T>(0)};
            InitConstValue(dOutL1_[slot], zeroDOutParams);
        }
        pipe->InitBuffer(l0aBuffer_, L0_OPERAND_BYTES);
        pipe->InitBuffer(l0bBuffer_, L0_OPERAND_BYTES);
        pipe->InitBuffer(l0cBuffer_, L0_RESULT_BYTES);
        l0a_ = l0aBuffer_.Get<T>();
        l0b_ = l0bBuffer_.Get<T>();
        l0c_ = l0cBuffer_.Get<float>();
        // 未被 TPipe::Init 预置（id0/1/2）的 M_MTE1 event id，供 Matmul 的
        // M→MTE1 fence 专用；与官方 GemmExecNmNopingpong 同一模式。
        mToMte1Event_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::M_MTE1));
        vMTE1ToMTE2_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE1_MTE2>());
        qDOutMTE1ToMTE2_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE1_MTE2>());
        // 首个 V 分片没有旧的 L1 读取；之后每轮由上一次 Matmul 释放该事件。
        SetFlag<HardEvent::MTE1_MTE2>(vMTE1ToMTE2_);
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            slotMTE1ToMTE2_[slot] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE1_MTE2>());
            // 初始槽无需等待旧读者；预置一次可复用事件，供首个 tile 消费。
            SetFlag<HardEvent::MTE1_MTE2>(slotMTE1ToMTE2_[slot]);
        }
    }

    __aicore__ inline void ProcessMm12(QsagContext<T, Tiling>& ctx, const TileTask& task, bool firstTile)
    {
        const QsagParams& params = ctx.params;
        const uint32_t kvWidth = deterministic ? task.KvWidth() : task.NzRows();
        const uint32_t slot = task.id % SLOT_COUNT;
        currentQueryL1_ = queryL1_[task.querySlot];
        currentDOutL1_ = dOutL1_[task.querySlot];
        AscendC::WaitEvent(GATHER_READY);
        if (firstTile) {
            LoadQueryToL1(ctx, task.token, task.head, params.groupRows);
        }
        // 上一轮在最后一次 L1 读取后设置释放事件；复用前不等待该事件之后的其他 MTE1 操作。
        WaitFlag<HardEvent::MTE1_MTE2>(slotMTE1ToMTE2_[slot]);
        // K 完整驻留至 MM3；V 仅缓存一个 D 分片。
        CopySelectedToL1(keyL1_[slot], ctx.selectedKey[slot], kvWidth, params.headDimAligned, params.headDimAligned);
        for (uint32_t dStart = 0; dStart < params.valueDimAligned; dStart += params.dTile) {
            const uint32_t width = Min(params.dTile, params.valueDimAligned - dStart);
            // 上一个 V 分片已搬入 L0B，才允许覆盖当前 L1 槽。
            WaitFlag<HardEvent::MTE1_MTE2>(vMTE1ToMTE2_);
            CopySelectedToL1(valueL1_[slot], ctx.selectedValue[slot][dStart], kvWidth, width, params.valueDimAligned);
            Matmul(currentDOutL1_[dStart * params.groupCapacity], valueL1_[slot], params.groupCapacity, width, kvWidth,
                   width, false, false, params.groupCapacity, kvWidth, width, dStart == 0);
            SetFlag<HardEvent::MTE1_MTE2>(vMTE1ToMTE2_);
        }
        // Selected K/V in GM are no longer read after the last V slice reaches L1.
        CrossCoreSetFlag<2, PIPE_MTE2>(KV_FREE);
        // 普通模式下 Vector 仍按完整行读取得分和梯度。
        const uint32_t scoreStride = deterministic ? kvWidth : params.kvTileSize;
        StoreL0cToGm(ctx.gradGm[slot], AIV_PER_CUBE * params.rowsPerAiv, kvWidth, params.groupCapacity, scoreStride,
                     false);
        for (uint32_t dStart = 0; dStart < params.headDimAligned; dStart += params.dTile) {
            const uint32_t width = Min(params.dTile, params.headDimAligned - dStart);
            Matmul(currentQueryL1_[dStart * params.groupCapacity], keyL1_[slot][dStart * kvWidth], params.groupCapacity,
                   width, kvWidth, width, false, false, params.groupCapacity, kvWidth, width, dStart == 0);
        }
        StoreL0cToGm(ctx.scoreGm[slot], AIV_PER_CUBE * params.rowsPerAiv, kvWidth, params.groupCapacity, scoreStride,
                     false);
        CrossCoreSetFlag<2, PIPE_FIX>(SCORE_READY);
    }

    __aicore__ inline void ProcessMm345(QsagContext<T, Tiling>& ctx, const TileTask& task)
    {
        const QsagParams& params = ctx.params;
        const uint32_t kvWidth = deterministic ? task.KvWidth() : task.NzRows();
        const uint32_t slot = task.id % SLOT_COUNT;
        currentQueryL1_ = queryL1_[task.querySlot];
        currentDOutL1_ = dOutL1_[task.querySlot];
        AscendC::WaitEvent(PROBABILITY_READY);
        const uint32_t probabilitySlot = params.splitProbability ? 0 : slot;
        if (params.splitProbability) {
            // MM3/4/5 share one L1 slot for both planes. Finish the previous task's L1 reads before reusing it.
            SetFlag<HardEvent::MTE1_MTE2>(qDOutMTE1ToMTE2_);
            WaitFlag<HardEvent::MTE1_MTE2>(qDOutMTE1ToMTE2_);
        }
        // AIV 已把 P/dS 写回 GM ND [gcap][ktile]；AIC Nd2Nz 读回 L1 NZ 供 MM4/MM5。
        Nd2NzParams copyParams;
        copyParams.ndNum = 1;
        copyParams.nValue = params.groupCapacity;
        copyParams.dValue = kvWidth;
        copyParams.srcDValue = params.kvTileSize;
        copyParams.srcNdMatrixStride = 0;
        copyParams.dstNzC0Stride = params.groupCapacity;
        copyParams.dstNzNStride = 1;
        copyParams.dstNzMatrixStride = 0;
        DataCopy(probabilityL1_[probabilitySlot], ctx.probabilityGm[slot], copyParams);
        DataCopy(dsProbabilityL1_[probabilitySlot], ctx.dsProbabilityGm[slot], copyParams);
        const uint32_t planeElements = params.groupCapacity * params.kvTileSize;
        if (params.splitProbability) {
            DataCopy(probabilityL1_[probabilitySlot][planeElements], ctx.probabilityGm[slot][planeElements],
                     copyParams);
            DataCopy(dsProbabilityL1_[probabilitySlot][planeElements], ctx.dsProbabilityGm[slot][planeElements],
                     copyParams);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        // dQ 的行是 query head，直接累加到 [T1,N1,Dp]；不借用 [Ktile,Dp] 的 MM4 区。
        const uint64_t dQueryOffset = Offset(ctx.tiling, task.token, task.head, true, params.headDimAligned);
        const uint64_t dQueryStride =
            ctx.tiling->inputLayout == 1 ? ctx.tiling->qSeqLen * params.headDimAligned : params.headDimAligned;
        for (uint32_t dStart = 0; dStart < params.headDimAligned; dStart += params.dTile) {
            const uint32_t width = Min(params.dTile, params.headDimAligned - dStart);
            Matmul(dsProbabilityL1_[probabilitySlot], keyL1_[slot][dStart * kvWidth], params.groupCapacity, kvWidth,
                   kvWidth, width, false, true, params.groupCapacity, width, kvWidth);
            if (params.splitProbability) {
                Matmul(dsProbabilityL1_[probabilitySlot][planeElements], keyL1_[slot][dStart * kvWidth],
                       params.groupCapacity, kvWidth, kvWidth, width, false, true, params.groupCapacity, width, kvWidth,
                       false);
            }
            StoreL0cToGm(ctx.dQueryWorkspace[dQueryOffset + dStart], params.groupRows, width, params.groupCapacity,
                         dQueryStride, true);
        }
        // MM4/MM5 的行是被选 KV token，等 Scatter 释放旧结果后再写入。
        const uint32_t resultRows = task.NzRows();
        const uint32_t storeRows = deterministic ? task.selected : resultRows;
        AscendC::WaitEvent(RESULT_FREE);
        for (uint32_t dStart = 0; dStart < params.headDimAligned; dStart += params.dTile) {
            const uint32_t width = Min(params.dTile, params.headDimAligned - dStart);
            Matmul(dsProbabilityL1_[probabilitySlot], currentQueryL1_[dStart * params.groupCapacity],
                   params.groupCapacity, resultRows, params.groupCapacity, width, true, true, resultRows, width,
                   params.groupCapacity);
            if (params.splitProbability) {
                Matmul(dsProbabilityL1_[probabilitySlot][planeElements], currentQueryL1_[dStart * params.groupCapacity],
                       params.groupCapacity, resultRows, params.groupCapacity, width, true, true, resultRows, width,
                       params.groupCapacity, false);
            }
            StoreL0cToGm(ctx.mm4[slot][dStart], storeRows, width, resultRows, params.headDimAligned, false);
            if (dStart < params.valueDimAligned) {
                const uint32_t valueWidth = Min(params.dTile, params.valueDimAligned - dStart);
                Matmul(probabilityL1_[probabilitySlot], currentDOutL1_[dStart * params.groupCapacity],
                       params.groupCapacity, resultRows, params.groupCapacity, valueWidth, true, true, resultRows,
                       valueWidth, params.groupCapacity);
                if (params.splitProbability) {
                    Matmul(probabilityL1_[probabilitySlot][planeElements],
                           currentDOutL1_[dStart * params.groupCapacity], params.groupCapacity, resultRows,
                           params.groupCapacity, valueWidth, true, true, resultRows, valueWidth, params.groupCapacity,
                           false);
                }
                StoreL0cToGm(ctx.mm5[slot][dStart], storeRows, valueWidth, resultRows, params.valueDimAligned, false);
            }
        }
        // 本槽 K/V/P/dS 的最后一次 MTE1 读取已发射，待下次 MTE2 覆盖前消费。
        SetFlag<HardEvent::MTE1_MTE2>(slotMTE1ToMTE2_[slot]);
        CrossCoreSetFlag<2, PIPE_FIX>(RESULT_READY);
    }

    __aicore__ inline void Destroy(TPipe* pipe)
    {
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(slotMTE1ToMTE2_[slot]);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(vMTE1ToMTE2_);
        PipeBarrier<PIPE_MTE2>();
        pipe->ReleaseEventID<HardEvent::MTE1_MTE2>(vMTE1ToMTE2_);
        pipe->ReleaseEventID<HardEvent::MTE1_MTE2>(qDOutMTE1ToMTE2_);
        for (uint32_t slot = 0; slot < SLOT_COUNT; ++slot) {
            pipe->ReleaseEventID<HardEvent::MTE1_MTE2>(slotMTE1ToMTE2_[slot]);
        }
    }

private:
    __aicore__ inline LocalTensor<T> TakeL1(uint32_t elements, uint32_t& offset)
    {
        auto tensor = l1Buffer_.GetWithOffset<T>(elements, offset);
        offset += elements * sizeof(T);
        return tensor;
    }

    // ND [rows, dp] -> NZ [dp/16][gcap/16][16][16]
    __aicore__ inline void CopySelectedToL1(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t kvWidth, uint32_t columns,
                                            uint32_t sourceRowPitch)
    {
        Nd2NzParams copyParams;
        copyParams.ndNum = 1;
        copyParams.nValue = kvWidth;
        copyParams.dValue = columns;
        copyParams.srcDValue = sourceRowPitch;
        copyParams.srcNdMatrixStride = 0;
        copyParams.dstNzC0Stride = kvWidth;
        copyParams.dstNzNStride = 1;
        copyParams.dstNzMatrixStride = 0;
        DataCopy(dst, src, copyParams);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void LoadQueryToL1(QsagContext<T, Tiling>& ctx, uint64_t token, uint64_t head, uint32_t rows)
    {
        const QsagParams& params = ctx.params;
        // 调用前已等待首个 GatherReady，保证 Pre 的 Q/dO padding 已写完。
        // 上一 owner 的 L1->L0 读取完成后，才允许 MTE2 覆盖 Q/dO 槽。
        SetFlag<HardEvent::MTE1_MTE2>(qDOutMTE1ToMTE2_);
        WaitFlag<HardEvent::MTE1_MTE2>(qDOutMTE1ToMTE2_);
        const auto query = params.headDim == params.headDimAligned ? ctx.query : ctx.queryPadded;
        const auto dOut = params.valueDim == params.valueDimAligned ? ctx.dOut : ctx.dOutPadded;
        LoadQueryRows(ctx, currentQueryL1_, query, token, head, rows, params.headDimAligned);
        LoadQueryRows(ctx, currentDOutL1_, dOut, token, head, rows, params.valueDimAligned);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void LoadQueryRows(const QsagContext<T, Tiling>& ctx, LocalTensor<T> dst, GlobalTensor<T> src,
                                         uint64_t token, uint64_t head, uint32_t rows, uint32_t width)
    {
        const uint64_t offset = Offset(ctx.tiling, token, head, true, width);
        const uint64_t stride = ctx.tiling->inputLayout == 1 ? ctx.tiling->qSeqLen * width : width;
        Nd2NzParams copyParams;
        copyParams.ndNum = 1;
        copyParams.nValue = rows;
        copyParams.dValue = width;
        copyParams.srcDValue = stride;
        copyParams.srcNdMatrixStride = 0;
        copyParams.dstNzC0Stride = ctx.params.groupCapacity;
        copyParams.dstNzNStride = 1;
        copyParams.dstNzMatrixStride = 0;
        if (stride <= MAX_ND2NZ_SRC_STRIDE) {
            DataCopy(dst, src[offset], copyParams);
        } else {
            // Long BNSD can exceed the ND2NZ source pitch limit. Copy one row at a time.
            copyParams.nValue = 1;
            copyParams.srcDValue = width;
            for (uint32_t row = 0; row < rows; ++row) {
                DataCopy(dst[row * NZ_WIDTH], src[offset + row * stride], copyParams);
            }
        }
    }

    // L1(zN)→L0A，目标恒为 zZ[m][k]（dav_c220 的 V2 L1→L0 不可用，必须用 V1）。
    __aicore__ inline void LoadNzA(LocalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t cols, bool transpose)
    {
        LoadData2DParams params;
        params.startIndex = 0;
        params.dstGap = 0;
        params.sid = 0;
        params.addrMode = 0;
        if (!transpose) {
            params.repeatTimes = static_cast<uint8_t>(cols / NZ_WIDTH);
            params.srcStride = static_cast<uint16_t>(rows / NZ_WIDTH);
            params.ifTranspose = false;
            for (uint32_t i = 0; i < rows / NZ_WIDTH; ++i) {
                LoadData(dst[i * cols * NZ_WIDTH], src[i * NZ_WIDTH * NZ_WIDTH], params);
            }
        } else {
            params.srcStride = 1;
            params.ifTranspose = true;
            for (uint32_t i = 0; i < cols / NZ_WIDTH; ++i) {
                params.startIndex = static_cast<uint16_t>(i * (rows / NZ_WIDTH));
                params.repeatTimes = static_cast<uint8_t>(rows / NZ_WIDTH);
                LoadData(dst[i * rows * NZ_WIDTH], src, params);
            }
        }
    }

    // L1(zN)→L0B，目标恒为 nZ[k][n]。
    __aicore__ inline void LoadNzB(LocalTensor<T> dst, LocalTensor<T> src, uint32_t rows, uint32_t cols, bool transpose)
    {
        LoadData2DParams params;
        params.startIndex = 0;
        params.dstGap = 0;
        params.sid = 0;
        params.addrMode = 0;
        if (transpose) {
            params.repeatTimes = static_cast<uint8_t>(cols / NZ_WIDTH);
            params.srcStride = static_cast<uint16_t>(rows / NZ_WIDTH);
            params.ifTranspose = true;
            for (uint32_t i = 0; i < rows / NZ_WIDTH; ++i) {
                LoadData(dst[i * cols * NZ_WIDTH], src[i * NZ_WIDTH * NZ_WIDTH], params);
            }
        } else {
            params.srcStride = 1;
            params.ifTranspose = false;
            for (uint32_t i = 0; i < cols / NZ_WIDTH; ++i) {
                params.startIndex = static_cast<uint16_t>(i * (rows / NZ_WIDTH));
                params.repeatTimes = static_cast<uint8_t>(rows / NZ_WIDTH);
                LoadData(dst[i * rows * NZ_WIDTH], src, params);
            }
        }
    }

    __aicore__ inline void Matmul(LocalTensor<T> left, LocalTensor<T> right, uint32_t leftRows, uint32_t leftCols,
                                  uint32_t rightRows, uint32_t rightCols, bool transposeLeft, bool transposeRight,
                                  uint32_t m, uint32_t n, uint32_t k, bool firstReduction = true)
    {
        // Complete previous consumers before reusing the sole L0 operands/result.
        SetFlag<HardEvent::M_MTE1>(mToMte1Event_);
        WaitFlag<HardEvent::M_MTE1>(mToMte1Event_);
        LoadNzA(l0a_, left, leftRows, leftCols, transposeLeft);
        LoadNzB(l0b_, right, rightRows, rightCols, transposeRight);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        MmadParams params;
        params.m = m;
        params.n = n;
        params.k = k;
        // Explicit M/FIX events own L0C lifetime; do not combine with the
        // implicit unitFlag locking protocol.
        params.cmatrixInitVal = firstReduction;
        params.unitFlag = 0;
        Mmad(l0c_, l0a_, l0b_, params);
    }

    __aicore__ inline void StoreL0cToGm(GlobalTensor<float> dst, uint32_t rows, uint32_t cols, uint32_t sourceRows,
                                        uint64_t stride, bool atomic)
    {
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 params;
        params.mSize = rows;
        params.nSize = cols;
        params.srcStride = sourceRows;
        params.unitFlag = 0;
        if (atomic) {
            // SetAtomicType 只设置数据类型，不会把搬运模式切到原子加；
            // dQ 的每个 tile 都写同一批行，必须显式使用 SetAtomicAdd 才能累加。
            SetAtomicAdd<float>();
        }
        if (stride <= MAX_FIXPIPE_STRIDE) {
            params.dstStride = static_cast<uint32_t>(stride);
            Fixpipe<float, float, CFG_ROW_MAJOR>(dst, l0c_, params);
        } else {
            // 超长 BNSD 的 head 步长不能截断到 32 位，改为逐行写出并保留 64 位 GM 偏移。
            params.mSize = 1;
            params.dstStride = cols;
            for (uint32_t row = 0; row < rows; ++row) {
                Fixpipe<float, float, CFG_ROW_MAJOR>(dst[row * stride], l0c_[row * NZ_WIDTH], params);
            }
        }
        if (atomic) {
            SetAtomicNone();
        }
    }

    TBuf<TPosition::A1> l1Buffer_;
    TBuf<TPosition::A2> l0aBuffer_;
    TBuf<TPosition::B2> l0bBuffer_;
    TBuf<TPosition::CO1> l0cBuffer_;
    LocalTensor<T> queryL1_[SLOT_COUNT];
    LocalTensor<T> dOutL1_[SLOT_COUNT];
    LocalTensor<T> keyL1_[SLOT_COUNT];
    LocalTensor<T> valueL1_[SLOT_COUNT];
    LocalTensor<T> probabilityL1_[SLOT_COUNT];
    LocalTensor<T> dsProbabilityL1_[SLOT_COUNT];
    LocalTensor<T> currentQueryL1_;
    LocalTensor<T> currentDOutL1_;
    LocalTensor<T> l0a_;
    LocalTensor<T> l0b_;
    LocalTensor<float> l0c_;
    event_t mToMte1Event_;
    event_t vMTE1ToMTE2_;
    event_t qDOutMTE1ToMTE2_;
    event_t slotMTE1ToMTE2_[SLOT_COUNT];
};

} // namespace QSAG
#endif // ATTENTION_QSAG_CUBE_ENGINE_ARCH22_H
