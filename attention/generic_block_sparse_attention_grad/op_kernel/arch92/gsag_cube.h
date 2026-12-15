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

namespace Gsag92 {
using namespace AscendC;
constexpr int M = 64;
constexpr int N = 128;
constexpr int MAX_D = 128;
constexpr int SLOT_ELEMS = M * N;
constexpr FixpipeConfig FIX_TO_UB{CO2Layout::ROW_MAJOR, true};
constexpr FixpipeConfig FIX_TO_GM{CO2Layout::ROW_MAJOR, false};

__aicore__ inline int Align16(int v)
{
    return (v + 15) / 16 * 16;
}

template <HardEvent E>
__aicore__ inline void Fence(event_t event = EVENT_ID0)
{
    SetFlag<E>(event);
    WaitFlag<E>(event);
}

template <typename T>
class Cube {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        static_assert(2 * L0_SLOT_BYTES <= 64 * 1024, "L0A/L0B ping-pong exceeds the per-side budget");
        static_assert(L0C_ELEMS * sizeof(float) <= 256 * 1024, "L0C allocation exceeds the arch92 budget");
        pipe.InitBuffer(a_, 2 * L0_SLOT_BYTES);
        pipe.InitBuffer(b_, 2 * L0_SLOT_BYTES);
        pipe.InitBuffer(c_, L0C_ELEMS * sizeof(float));
        l0Slot_ = 0;
        resultSlot_ = 0;
        SetFlag<HardEvent::M_MTE1>(L0_EVENT_0);
        SetFlag<HardEvent::M_MTE1>(L0_EVENT_1);
        for (uint32_t slot = 0; slot < RESULT_SLOTS; ++slot) {
            SetFlag<HardEvent::FIX_M>(ResultEvent(slot));
        }
    }

    __aicore__ inline void Drain()
    {
        // Consume even the unused initial credits on idle cores.
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT_0);
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT_1);
        for (uint32_t slot = 0; slot < RESULT_SLOTS; ++slot) {
            WaitFlag<HardEvent::FIX_M>(ResultEvent(slot));
        }
    }

    __aicore__ inline LocalTensor<float> Dk()
    {
        return c_.template Get<float>()[RESULT_SLOTS * TMP_ELEMS];
    }
    __aicore__ inline LocalTensor<float> Dv()
    {
        return c_.template Get<float>()[RESULT_SLOTS * TMP_ELEMS + KV_ACC_ELEMS];
    }

    __aicore__ inline void ReadKv(LocalTensor<T> dst, GlobalTensor<T> src, int rows, int d, uint32_t pitch)
    {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = d;
        p.srcDValue = pitch;
        p.dstNzC0Stride = Align16(rows);
        p.dstNzNStride = 1;
        DataCopy(dst, src, p);
    }

    // All L1 operands are full, tightly packed NZ. leftT/rightT describe
    // physical L1-to-L0 transposes (a normal right operand computes X*Y^T).
    template <bool leftT, bool rightT>
    __aicore__ inline void Multiply(LocalTensor<T> left, LocalTensor<T> right, LocalTensor<float> acc, int m, int n,
                                    int k, bool init)
    {
        // A and B always move together. The phase spans all five products and owner boundaries.
        const event_t slotEvent = l0Slot_ == 0 ? L0_EVENT_0 : L0_EVENT_1;
        const uint32_t offset = l0Slot_ * L0_SLOT_BYTES;
        WaitFlag<HardEvent::M_MTE1>(slotEvent);
        LocalTensor<T> a = a_.template GetWithOffset<T>(N * MAX_D, offset);
        LocalTensor<T> b = b_.template GetWithOffset<T>(N * MAX_D, offset);
        Load<leftT>(a, left, Align16(leftT ? k : m), Align16(leftT ? m : k));
        Load<rightT>(b, right, Align16(rightT ? k : n), Align16(rightT ? n : k));
        SetFlag<HardEvent::MTE1_M>(slotEvent);
        WaitFlag<HardEvent::MTE1_M>(slotEvent);
        MmadParams p{};
        p.m = m == 1 ? 2 : m;
        p.n = n;
        p.k = k;
        p.cmatrixInitVal = init;
        p.unitFlag = 0;
        Mmad(acc, a, b, p);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(slotEvent);
        l0Slot_ ^= 1U;
    }

    // Fixpipe owns a result slot until its read finishes. Defer the wait to
    // the next write to that slot. The prologue can issue two score/dP pairs.
    template <bool rightT>
    __aicore__ inline void MultiplyToUb(LocalTensor<float> dst, LocalTensor<T> left, LocalTensor<T> right, int m, int n,
                                        int k, int exportN, uint32_t stride)
    {
        const event_t event = ResultEvent(resultSlot_);
        const auto result = c_.template Get<float>()[resultSlot_ * TMP_ELEMS];
        WaitFlag<HardEvent::FIX_M>(event);
        Multiply<false, rightT>(left, right, result, m, n, k, true);
        SetFlag<HardEvent::M_FIX>(event);
        WaitFlag<HardEvent::M_FIX>(event);
        WriteResult<true>(dst, result, m, exportN, stride);
        SetFlag<HardEvent::FIX_M>(event);
        resultSlot_ = (resultSlot_ + 1) % RESULT_SLOTS;
    }

    __aicore__ inline void ExportKv(GlobalTensor<float> dst, LocalTensor<float> src, int m, int n, uint32_t stride)
    {
        Fence<HardEvent::M_FIX>();
        WriteResult<false>(dst, src, m, n, stride);
        Fence<HardEvent::FIX_M>();
    }

private:
    static constexpr uint32_t L0_SLOT_BYTES = N * MAX_D * sizeof(T);
    static constexpr uint32_t RESULT_SLOTS = 4;
    static constexpr uint32_t TMP_ELEMS = M * N;
    static constexpr uint32_t KV_ACC_ELEMS = N * MAX_D;
    static constexpr uint32_t L0C_ELEMS = RESULT_SLOTS * TMP_ELEMS + 2 * KV_ACC_ELEMS;
    static constexpr event_t L0_EVENT_0 = static_cast<event_t>(EVENT_ID3);
    static constexpr event_t L0_EVENT_1 = static_cast<event_t>(EVENT_ID4);
    uint32_t l0Slot_;
    uint32_t resultSlot_;

    __aicore__ inline static event_t ResultEvent(uint32_t slot)
    {
        // Reserve EVENT_ID0 for dKV stores and IDs 3/4 for the L0A/L0B slots.
        return static_cast<event_t>(slot < 2 ? EVENT_ID1 + slot : EVENT_ID5 + slot - 2);
    }

    template <bool toUb, typename Dest>
    __aicore__ inline void WriteResult(Dest dst, LocalTensor<float> src, int m, int n, uint32_t stride)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
        p.mSize = m;
        p.nSize = n;
        p.srcStride = Align16(m);
        p.dstStride = stride;
        p.dualDstCtl = 0;
        p.subBlockId = 0;
        p.unitFlag = 0;
        p.params.ndNum = 1;
        if constexpr (toUb) {
            Fixpipe<float, float, FIX_TO_UB>(dst, src, p);
        } else {
            Fixpipe<float, float, FIX_TO_GM>(dst, src, p);
        }
    }

    template <bool transpose>
    __aicore__ inline void Load(LocalTensor<T> dst, LocalTensor<T> src, int rows, int cols)
    {
        LoadData2DParamsV2 p{};
        p.kStep = cols / 16;
        p.srcStride = rows / 16;
        p.ifTranspose = transpose;
        if constexpr (transpose) {
            p.mStep = 1;
            p.dstStride = 1;
            for (int i = 0; i < rows / 16; ++i) {
                p.mStartPosition = i;
                LoadData(dst[i * cols * 16], src, p);
            }
        } else {
            p.mStep = rows / 16;
            p.dstStride = rows / 16;
            LoadData(dst, src, p);
        }
    }

    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
};
} // namespace Gsag92
