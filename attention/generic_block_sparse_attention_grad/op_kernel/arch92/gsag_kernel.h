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
#include "gsag_vector.h"
#include "gsag_metadata_layout.h"

namespace Gsag92 {
using namespace AscendC;
enum Layout {
    BSND,
    BNSD,
    TND
};

// Four paired mode-4 event streams. A producer sets exactly one flag per slot;
// reusing a score/dQ slot requires the consumer to prepare its next Q tile.
enum PairEvent {
    Q_READY = 0,
    MM_READY = 2,
    PS_READY = 4,
    DQ_READY = 6,
    INPUT_FREE = 8,
    KV_WRITTEN = 10
};
static_assert(M == gsag::arch92::BASE_M && N == gsag::arch92::BASE_N, "metadata/kernel tile mismatch");
__aicore__ inline int64_t Min(int64_t x, int64_t y)
{
    return x < y ? x : y;
}
__aicore__ inline int Clamp(int64_t x, int64_t hi)
{
    return x <= 0 ? 0 : static_cast<int>(Min(x, hi));
}

struct Owner {
    int b, head, j, n;
    int64_t q0, k0, qLen, kLen, start, idxBase, packed, kvRow;
};

template <typename T, Layout L, typename Tiling>
class Kernel {
public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dout, GM_ADDR out, GM_ADDR lse, GM_ADDR indices,
                               GM_ADDR counts, GM_ADDR metadata, GM_ADDR cuQ, GM_ADDR cuK, GM_ADDR usedQ, GM_ADDR usedK,
                               GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR workspace, const Tiling* t, TPipe& pipe)
    {
        t_ = t;
        d_ = t->headDim;
        dp_ = Align16(d_);
        group_ = t->qGroup;
        qRows_ = static_cast<int64_t>(t->qSeqLen) * t->qHeadNum;
        kRows_ = static_cast<int64_t>(t->kvSeqLen) * t->kvHeadNum;
        if constexpr (L != TND) {
            qRows_ *= t->batchNum;
            kRows_ *= t->batchNum;
        }
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(k));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v));
        dout_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dout));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out));
        lse_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
        dq_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dq));
        dk_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dk));
        dv_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dv));
        delta_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + t->sftgWorkspaceOffset));
        wq_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + t->dqWorkspaceOffset));
        wk_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + t->dkWorkspaceOffset));
        wv_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + t->dvWorkspaceOffset));
        idx_ = reinterpret_cast<__gm__ int32_t*>(indices);
        count_ = reinterpret_cast<__gm__ int32_t*>(counts);
        meta_ = reinterpret_cast<__gm__ int32_t*>(metadata);
        cuQ_ = reinterpret_cast<__gm__ int64_t*>(cuQ);
        cuK_ = reinterpret_cast<__gm__ int64_t*>(cuK);
        usedQ_ = reinterpret_cast<__gm__ int32_t*>(usedQ);
        usedK_ = reinterpret_cast<__gm__ int32_t*>(usedK);
        mem_.Init(pipe);
        if ASCEND_IS_AIC {
            cube_.Init(pipe);
        }
        if ASCEND_IS_AIV {
            Preprocess();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if ASCEND_IS_AIV {
            mem_.InitStages();
        }
        Work();
        // Last dK/dV Fixpipe may still be in flight when the paired vector
        // consumes INPUT_FREE (which protects L1 only). Join it before post.
        if ASCEND_IS_AIC {
            cube_.Drain();
            CrossCoreSetFlag<4, PIPE_FIX>(KV_WRITTEN);
        }
        if ASCEND_IS_AIV {
            mem_.DrainStages();
            CrossCoreWaitFlag<4, PIPE_MTE2>(KV_WRITTEN);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if ASCEND_IS_AIV {
            Finish<true>(dq_, wq_, qRows_);
            Finish<true>(dk_, wk_, kRows_);
            Finish<false>(dv_, wv_, kRows_);
        }
    }

private:
    // Full, contiguous physical row numbering; used lengths only limit visibility.
    __aicore__ inline int64_t Row(int b, int h, int64_t s, int64_t prefix, int64_t seq, int64_t heads)
    {
        if constexpr (L == TND) {
            return (prefix + s) * heads + h;
        }
        if constexpr (L == BNSD) {
            return (static_cast<int64_t>(b) * heads + h) * seq + s;
        }
        return (b * seq + s) * heads + h;
    }

    __aicore__ inline bool Decode(int64_t pos, Owner& o)
    {
        using namespace gsag::arch92;
        o.b = meta_[pos + BATCH];
        o.head = meta_[pos + KV_HEAD];
        o.j = meta_[pos + KV_BLOCK];
        int offset = meta_[pos + KV_OFFSET];
        if (static_cast<uint32_t>(o.b) >= t_->batchNum || static_cast<uint32_t>(o.head) >= t_->kvHeadNum ||
            static_cast<uint32_t>(o.j) >= t_->numJ || static_cast<uint32_t>(offset) >= t_->BlockY || offset % N) {
            return false;
        }
        o.q0 = 0;
        o.k0 = 0;
        o.qLen = t_->qSeqLen;
        o.kLen = t_->kvSeqLen;
        if constexpr (L == TND) {
            o.q0 = cuQ_[o.b];
            o.k0 = cuK_[o.b];
            int64_t qEnd = cuQ_[o.b + 1], kEnd = cuK_[o.b + 1];
            if (o.q0 < 0 || o.k0 < 0 || qEnd < o.q0 || kEnd < o.k0 || static_cast<uint64_t>(qEnd) > t_->qSeqLen ||
                static_cast<uint64_t>(kEnd) > t_->kvSeqLen) {
                return false;
            }
            o.qLen = qEnd - o.q0;
            o.kLen = kEnd - o.k0;
        }
        if (usedQ_ != nullptr) {
            o.qLen = Min(o.qLen, usedQ_[o.b]);
        }
        if (usedK_ != nullptr) {
            o.kLen = Min(o.kLen, usedK_[o.b]);
        }
        o.start = static_cast<int64_t>(o.j) * t_->BlockY + offset;
        o.n = Clamp(o.kLen - o.start, Min(N, t_->BlockY - offset));
        const int64_t list = (static_cast<int64_t>(o.b) * t_->kvHeadNum + o.head) * t_->numJ + o.j;
        o.idxBase = list * t_->maxS1;
        o.packed = static_cast<int64_t>(Clamp(count_[list], t_->maxS1)) * group_;
        o.kvRow = Row(o.b, o.head, o.start, o.k0, t_->kvSeqLen, t_->kvHeadNum);
        return o.packed > 0 && o.n > 0 && o.qLen > 0;
    }

    __aicore__ inline void Work()
    {
        using namespace gsag::arch92;
        if (t_->metadataWords < HEADER_WORDS || meta_[MAGIC] != ABI_MAGIC) {
            return;
        }
        const int cores = meta_[CORE_COUNT];
        const int total = meta_[TASK_COUNT];
        const int64_t header = HEADER_WORDS + 2LL * cores;
        if (cores < 1 || cores > MAX_CORES || total < 0 || meta_[TILE_M] != M || meta_[TILE_N] != N ||
            meta_[GROUP_SIZE] != group_ || header + int64_t(total) * TASK_WORDS > t_->metadataWords) {
            return;
        }
        for (int vc = GetBlockIdx(); vc < cores; vc += GetBlockNum()) {
            int begin = meta_[HEADER_WORDS + vc], end = meta_[HEADER_WORDS + cores + vc];
            if (begin < 0 || end < begin || end > total) {
                continue;
            }
            for (int task = begin; task < end; ++task) {
                Owner o;
                if (!Decode(header + static_cast<int64_t>(task) * TASK_WORDS, o)) {
                    continue;
                }
                if ASCEND_IS_AIC {
                    ComputeOwner(o);
                }
                if ASCEND_IS_AIV {
                    VectorOwner(o);
                }
            }
        }
    }

    __aicore__ inline void LoadKv(LocalTensor<T> dst, GlobalTensor<T> src, const Owner& o)
    {
        const int64_t pitch = (L == BNSD ? 1LL : static_cast<int64_t>(t_->kvHeadNum)) * d_;
        if (pitch <= 65535) {
            cube_.ReadKv(dst, src[o.kvRow * d_], o.n, d_, pitch);
        } else {
            // ND2NZ.srcDValue is 16-bit. Keep the physical NZ plane stride for a wide head axis.
            Nd2NzParams p{};
            p.ndNum = 1;
            p.nValue = 1;
            p.dValue = d_;
            p.srcDValue = d_;
            p.dstNzC0Stride = Align16(o.n);
            p.dstNzNStride = 1;
            for (int r = 0; r < o.n; ++r) {
                DataCopy(dst[r * 16], src[o.kvRow * d_ + r * pitch], p);
            }
        }
    }

    __aicore__ inline void Scores(const Owner& o, int m, int slot)
    {
        CrossCoreWaitFlag<4, PIPE_MTE1>(Q_READY + slot);
        const int nPad = Align16(o.n);
        cube_.template MultiplyToUb<false>(mem_.Score(slot), mem_.Q(slot), mem_.K(), m, o.n, d_, nPad, N);
        cube_.template MultiplyToUb<false>(mem_.Dp(slot), mem_.Do(slot), mem_.V(), m, o.n, d_, nPad, N);
        CrossCoreSetFlag<4, PIPE_FIX>(MM_READY + slot);
    }

    __aicore__ inline void ComputeOwner(const Owner& o)
    {
        LoadKv(mem_.K(), k_, o);
        LoadKv(mem_.V(), v_, o);
        Fence<HardEvent::MTE2_MTE1>();
        Scores(o, Min(M, o.packed), 0);
        for (int64_t base = 0; base < o.packed; base += M) {
            const int slot = (base / M) & 1;
            int m = Min(M, o.packed - base);
            if (base + M < o.packed) {
                Scores(o, Min(M, o.packed - base - M), 1 - slot);
            }
            CrossCoreWaitFlag<4, PIPE_MTE1>(PS_READY + slot);
            cube_.template MultiplyToUb<true>(mem_.Dq(slot), mem_.Ds(slot), mem_.K(), m, dp_, o.n, dp_, dp_);
            CrossCoreSetFlag<4, PIPE_FIX>(DQ_READY + slot);
            cube_.template Multiply<true, true>(mem_.Ds(slot), mem_.Q(slot), cube_.Dk(), o.n, dp_, m, base == 0);
            cube_.template Multiply<true, true>(mem_.P(slot), mem_.Do(slot), cube_.Dv(), o.n, dp_, m, base == 0);
            CrossCoreSetFlag<4, PIPE_MTE1>(INPUT_FREE + slot);
        }
        const uint32_t pitch = (L == BNSD ? 1U : t_->kvHeadNum) * dp_;
        cube_.ExportKv(wk_[o.kvRow * dp_], cube_.Dk(), o.n, dp_, pitch);
        cube_.ExportKv(wv_[o.kvRow * dp_], cube_.Dv(), o.n, dp_, pitch);
        Fence<HardEvent::MTE1_MTE2>();
    }

    __aicore__ inline static event_t InputEvent(int slot)
    {
        return static_cast<event_t>(EVENT_ID1 + slot);
    }

    __aicore__ inline void GatherInputs(const Owner& o, int64_t base, int inputSlot)
    {
        // Wait for prior vector reads before the scalar pipe rewrites this slot's limits.
        Fence<HardEvent::V_S>();
        int m = Min(M, o.packed - base);
        auto limits = mem_.Limits(inputSlot);
        auto q = mem_.NdQ(inputSlot), grad = mem_.NdDo(inputSlot);
        int ma = Align16(m);
        // A physical row always has MAX_D available to a full-register ND-to-NZ load.
        Duplicate(q.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), ma * MAX_D);
        Duplicate(grad.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), ma * MAX_D);
        const event_t ready = InputEvent(inputSlot);
        Fence<HardEvent::V_MTE2>(ready);
        int r = 0;
        while (r < m) {
            int64_t packed = base + r;
            int token = idx_[o.idxBase + packed / group_];
            int g = packed % group_;
            int len = Min(group_ - g, m - r);
            int valid = token >= 0 && token < o.qLen ? Clamp(token + o.kLen - o.qLen - o.start + 1, o.n) : 0;
            int h = o.head * group_ + g;
            int64_t first = Row(o.b, h, token, o.q0, t_->qSeqLen, t_->qHeadNum);
            if (valid > 0) {
                int64_t srcPitch = (L == BNSD ? static_cast<int64_t>(t_->qSeqLen) : 1LL) * d_;
                // For a wide BNSD stride use single-row DMA; byte strides are 32-bit.
                int batch = (srcPitch - d_) * sizeof(T) <= UINT32_MAX ? len : 1;
                for (int j = 0; j < len; j += batch) {
                    DataCopyExtParams cp{static_cast<uint16_t>(batch), static_cast<uint32_t>(d_ * sizeof(T)),
                                         batch > 1 ? static_cast<uint32_t>((srcPitch - d_) * sizeof(T)) : 0U,
                                         static_cast<uint32_t>((MAX_D - dp_) / 16), 0};
                    DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(dp_ - d_), 0};
                    DataCopyPad(q[(r + j) * MAX_D], q_[first * d_ + j * srcPitch], cp, pad);
                    DataCopyPad(grad[(r + j) * MAX_D], dout_[first * d_ + j * srcPitch], cp, pad);
                }
            }
            for (int j = 0; j < len; ++j) {
                int64_t row = first + j * (L == BNSD ? static_cast<int64_t>(t_->qSeqLen) : 1LL);
                rows_[inputSlot][r + j] = valid ? row : -1;
                limits.SetValue((r + j) * 8, valid);
                if (!valid) {
                    continue;
                }
                int64_t ls = L == TND ? row : (static_cast<int64_t>(o.b) * t_->qHeadNum + h + j) * t_->qSeqLen + token;
                DataCopyExtParams one{1, sizeof(float), 0, 0, 0};
                DataCopyPad(mem_.Lse(inputSlot)[(r + j) * 8], lse_[ls], one, {false, 0, 0, 0});
                DataCopyPad(mem_.Di(inputSlot)[(r + j) * 8], delta_[row], one, {false, 0, 0, 0});
            }
            r += len;
        }
        for (; r < ma; ++r) {
            limits.SetValue(r * 8, 0);
        }
        Fence<HardEvent::S_V>(ready);
        SetFlag<HardEvent::MTE2_V>(ready);
    }

    __aicore__ inline void PublishInputs(const Owner& o, int64_t base, int inputSlot, int slot)
    {
        WaitFlag<HardEvent::MTE2_V>(InputEvent(inputSlot));
        const int ma = Align16(Min(M, o.packed - base));
        mem_.StageInputs(slot, inputSlot, ma, dp_);
        CrossCoreSetFlag<4, PIPE_MTE3>(Q_READY + slot);
    }

    __aicore__ inline void VectorOwner(const Owner& o)
    {
        GatherInputs(o, 0, 0);
        PublishInputs(o, 0, 0, 0);
        if (o.packed > M) {
            GatherInputs(o, M, 1);
            PublishInputs(o, M, 1, 1);
        }
        for (int64_t base = 0; base < o.packed; base += M) {
            const int64_t tile = base / M;
            const int slot = tile & 1;
            const int inputSlot = tile % INPUT_SLOTS;
            const int aheadSlot = (tile + 2) % INPUT_SLOTS;
            const bool prefetch = base + 2 * M < o.packed;
            if (prefetch) {
                // Gather ahead of MM_READY without touching the current tile's UB inputs or L1 slots.
                GatherInputs(o, base + 2 * M, aheadSlot);
            }
            int m = Min(M, o.packed - base), ma = Align16(m);
            CrossCoreWaitFlag<4, PIPE_V>(MM_READY + slot);
            mem_.StageProbabilities(slot, inputSlot, ma, Align16(o.n), t_->softmaxScale);
            CrossCoreSetFlag<4, PIPE_MTE3>(PS_READY + slot);
            CrossCoreWaitFlag<4, PIPE_MTE3>(DQ_READY + slot);
            SetAtomicAdd<float>();
            for (int r = 0; r < m;) {
                int64_t row = rows_[inputSlot][r];
                int run = 1;
                if (row >= 0) {
                    while (r + run < m && rows_[inputSlot][r + run] == row + run) {
                        ++run;
                    }
                    DataCopy(wq_[row * dp_], mem_.Dq(slot)[r * dp_], run * dp_);
                }
                r += run;
            }
            SetAtomicNone();
            CrossCoreWaitFlag<4, PIPE_MTE3>(INPUT_FREE + slot);
            if (prefetch) {
                PublishInputs(o, base + 2 * M, aheadSlot, slot);
            }
        }
    }

    static constexpr int ROW_BATCH = 32;

    __aicore__ inline void Clear(GlobalTensor<float> dst, int64_t rows)
    {
        auto zero = mem_.Score(0);
        Duplicate(zero, 0.0f, ROW_BATCH * dp_);
        Fence<HardEvent::V_MTE3>();
        for (int64_t start = int64_t(GetBlockIdx()) * ROW_BATCH; start < rows;
             start += int64_t(GetBlockNum()) * ROW_BATCH) {
            DataCopy(dst[start * dp_], zero, Min(ROW_BATCH, rows - start) * dp_);
        }
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Preprocess()
    {
        Clear(wq_, qRows_);
        Clear(wk_, kRows_);
        Clear(wv_, kRows_);
        auto x = mem_.NdQ(), y = mem_.NdDo();
        auto a = mem_.Score(0), b = mem_.Dp(0), di = mem_.Di(0);
        for (int64_t start = int64_t(GetBlockIdx()) * ROW_BATCH; start < qRows_;
             start += int64_t(GetBlockNum()) * ROW_BATCH) {
            int rows = Min(ROW_BATCH, qRows_ - start);
            DataCopyExtParams cp{static_cast<uint16_t>(rows), static_cast<uint32_t>(d_ * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(dp_ - d_), 0};
            DataCopyPad(x, dout_[start * d_], cp, pad);
            DataCopyPad(y, out_[start * d_], cp, pad);
            Fence<HardEvent::MTE2_V>();
            AscendC::Cast(a, x, RoundMode::CAST_NONE, rows * dp_);
            AscendC::Cast(b, y, RoundMode::CAST_NONE, rows * dp_);
            PipeBarrier<PIPE_V>();
            Mul(a, a, b, rows * dp_);
            PipeBarrier<PIPE_V>();
            RowSums(a.GetPhyAddr(), di.GetPhyAddr(), rows, dp_);
            Fence<HardEvent::V_MTE3>();
            DataCopyExtParams outCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
            DataCopyPad(delta_[start], di, outCopy);
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::V_MTE2>();
        }
    }

    template <bool scale>
    __aicore__ inline void Finish(GlobalTensor<T> dst, GlobalTensor<float> src, int64_t total)
    {
        auto in = mem_.Score(0);
        auto cast = mem_.NdQ();
        for (int64_t start = int64_t(GetBlockIdx()) * ROW_BATCH; start < total;
             start += int64_t(GetBlockNum()) * ROW_BATCH) {
            int rows = Min(ROW_BATCH, total - start);
            int size = rows * dp_;
            DataCopy(in, src[start * dp_], size);
            Fence<HardEvent::MTE2_V>();
            if constexpr (scale) {
                Muls(in, in, t_->softmaxScale, size);
                PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(cast, in, RoundMode::CAST_RINT, size);
            Fence<HardEvent::V_MTE3>();
            DataCopyExtParams cp{static_cast<uint16_t>(rows), static_cast<uint32_t>(d_ * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst[start * d_], cast, cp);
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::V_MTE2>();
        }
    }

    const Tiling* t_;
    int d_, dp_, group_;
    int64_t qRows_, kRows_, rows_[INPUT_SLOTS][M];
    __gm__ int32_t *idx_, *count_, *meta_, *usedQ_, *usedK_;
    __gm__ int64_t *cuQ_, *cuK_;
    GlobalTensor<T> q_, k_, v_, dout_, out_, dq_, dk_, dv_;
    GlobalTensor<float> lse_, delta_, wq_, wk_, wv_;
    TileMemory<T> mem_;
    Cube<T> cube_;
};
} // namespace Gsag92
