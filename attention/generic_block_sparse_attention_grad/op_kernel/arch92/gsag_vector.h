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
#include "gsag_cube.h"

namespace Gsag92 {
using namespace AscendC;

// Full 128-column b16 registers store one 32-byte block to each NZ plane.
// Only UB has a skewed plane pitch. The MTE3 copy below compacts it in L1.
template <typename T>
__simd_vf__ inline void PackB16(uint64_t dst, uint64_t src, uint16_t rows)
{
    using namespace AscendC::Reg;
    RegTensor<T> x;
    auto all = CreateMask<T, MaskPattern::ALL>();
    uint32_t pitch = static_cast<uint32_t>(rows) + 1;
    for (uint16_t r = 0; r < rows; ++r) {
        LoadAlign<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, ((__ubuf__ T*&)src), MAX_D);
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)dst), x, pitch, 1,
                                                                                    all);
    }
}

constexpr Reg::CastTrait NZ_EVEN{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};
constexpr Reg::CastTrait NZ_ODD{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};

// Each input row occupies ceil16(D) values. LoadAlign may read a full vector,
// so the scratch buffer has one extra vector after the last physical row.
__simd_vf__ inline void RowSums(uint64_t src, uint64_t dst, uint16_t rows, uint32_t pitch)
{
    using namespace AscendC::Reg;
    RegTensor<float> x, partial, sum;
    MaskReg lane0 = CreateMask<float, MaskPattern::VL1>();
    UnalignReg output;
    for (uint16_t i = 0; i < rows; ++i) {
        Duplicate(sum, 0.0f);
        uint32_t remain = pitch;
        for (uint16_t chunk = 0; chunk < (pitch + 63) / 64; ++chunk) {
            auto valid = UpdateMask<float>(remain);
            LoadAlign(x, reinterpret_cast<__ubuf__ float*>(src) + i * pitch + chunk * 64);
            ReduceSum(partial, x, valid);
            Add(sum, sum, partial, lane0);
        }
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)dst), sum, output, 1);
    }
    vstas(output, ((__ubuf__ float*&)dst), 0, POST_UPDATE);
}

// Keep P/dS in registers through the cast and store straight to UB NZ.
template <typename T, uint16_t planePad>
__simd_vf__ inline void ProbabilityNz(uint64_t pNz, uint64_t dsNz, uint64_t scores, uint64_t dp, uint64_t lse,
                                      uint64_t delta, uint64_t limits, uint16_t rows, float scale)
{
    using namespace AscendC::Reg;
    RegTensor<float> pEven, pOdd, dsEven, dsOdd, l, di, zeros, scaleReg;
    RegTensor<int32_t> evenCol, oddCol, validCols;
    RegTensor<T> even, odd, nz;
    MaskReg visibleEven, visibleOdd;
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto all16 = CreateMask<T, MaskPattern::ALL>();
    const uint32_t nzPitch = static_cast<uint32_t>(rows) + planePad;
    Duplicate(zeros, 0.0f);
    Duplicate(scaleReg, scale);
    Arange(evenCol, static_cast<int32_t>(0));
    Reg::Add(evenCol, evenCol, evenCol, all);
    Reg::Adds(oddCol, evenCol, static_cast<int32_t>(1), all);
    for (uint16_t i = 0; i < rows; ++i) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(l, reinterpret_cast<__ubuf__ float*>(lse) + i * 8);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(di, reinterpret_cast<__ubuf__ float*>(delta) + i * 8);
        LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(validCols, reinterpret_cast<__ubuf__ int32_t*>(limits) + i * 8);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(pEven, pOdd,
                                                                                   ((__ubuf__ float*&)scores), N);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(dsEven, dsOdd,
                                                                                   ((__ubuf__ float*&)dp), N);
        Compare<int32_t, CMPMODE::LT>(visibleEven, evenCol, validCols, all);
        Compare<int32_t, CMPMODE::LT>(visibleOdd, oddCol, validCols, all);
        Mul(pEven, pEven, scaleReg, all);
        Mul(pOdd, pOdd, scaleReg, all);
        Sub(pEven, pEven, l, all);
        Sub(pOdd, pOdd, l, all);
        Exp(pEven, pEven, all);
        Exp(pOdd, pOdd, all);
        Sub(dsEven, dsEven, di, all);
        Sub(dsOdd, dsOdd, di, all);
        Mul(dsEven, dsEven, pEven, all);
        Mul(dsOdd, dsOdd, pOdd, all);
        // Select after the arithmetic also clears NaNs from all-masked or padded lanes.
        Select(pEven, pEven, zeros, visibleEven);
        Select(pOdd, pOdd, zeros, visibleOdd);
        Select(dsEven, dsEven, zeros, visibleEven);
        Select(dsOdd, dsOdd, zeros, visibleOdd);

        Reg::Cast<T, float, NZ_EVEN>(even, pEven, all16);
        Reg::Cast<T, float, NZ_ODD>(odd, pOdd, all16);
        Or((RegTensor<uint16_t>&)nz, (RegTensor<uint16_t>&)even, (RegTensor<uint16_t>&)odd, all16);
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)pNz), nz, nzPitch, 1,
                                                                                    all16);
        Reg::Cast<T, float, NZ_EVEN>(even, dsEven, all16);
        Reg::Cast<T, float, NZ_ODD>(odd, dsOdd, all16);
        Or((RegTensor<uint16_t>&)nz, (RegTensor<uint16_t>&)even, (RegTensor<uint16_t>&)odd, all16);
        StoreAlign<T, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(((__ubuf__ T*&)dsNz), nz, nzPitch,
                                                                                    1, all16);
    }
}

// UB (bytes). 32/64-byte skews make corresponding rows of score, dP and dQ
// start at different 32-byte blocks. Bank-conflict benefits require profiling.
constexpr uint32_t FP_TILE = SLOT_ELEMS * sizeof(float);
constexpr uint32_t T_TILE = M * MAX_D * sizeof(half);
constexpr int INPUT_SLOTS = 3;
constexpr uint32_t ND_SLOT_BYTES = 2 * (T_TILE + 32);
constexpr uint32_t S_BASE = 0;
constexpr uint32_t DP_BASE = S_BASE + 2 * FP_TILE + 32;
constexpr uint32_t DQ_BASE = DP_BASE + 2 * FP_TILE + 32;
constexpr uint32_t Q_BASE = DQ_BASE + 2 * FP_TILE + 32;
constexpr uint32_t DO_BASE = Q_BASE + T_TILE + 32;
constexpr uint32_t NZ_BASE = Q_BASE + INPUT_SLOTS * ND_SLOT_BYTES;
constexpr uint32_t NZ_BYTES = (M + 1) * MAX_D * sizeof(half);
constexpr uint32_t NZ_SECOND_BASE = NZ_BASE + NZ_BYTES + 32;
constexpr uint32_t P_NZ_BASE = NZ_SECOND_BASE + NZ_BYTES + 32;
constexpr uint32_t DS_NZ_BASE = P_NZ_BASE + NZ_BYTES + 32;
constexpr uint32_t LSE_BASE = DS_NZ_BASE + NZ_BYTES + 32;
constexpr uint16_t GRAD_NZ_PAD_ROWS = 0;
static_assert(GRAD_NZ_PAD_ROWS <= 1, "P/dS plane padding exceeds its UB slot");
constexpr uint32_t STAT_BYTES = M * 8 * sizeof(float);
constexpr uint32_t DI_BASE = LSE_BASE + INPUT_SLOTS * STAT_BYTES + 32;
constexpr uint32_t LIMIT_BASE = DI_BASE + INPUT_SLOTS * STAT_BYTES + 32;
constexpr uint32_t UB_BYTES = LIMIT_BASE + INPUT_SLOTS * STAT_BYTES;
static_assert(UB_BYTES <= 384 * 1024, "MSA UB allocation exceeds A6 capacity");

template <typename T>
class TileMemory {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(ub, UB_BYTES);
        pipe.InitBuffer(l1, (8 * SLOT_ELEMS + 2 * N * MAX_D) * sizeof(T));
    }
    __aicore__ inline LocalTensor<float> Score(int slot)
    {
        return FloatAt(S_BASE + FP_TILE * slot, SLOT_ELEMS);
    }
    __aicore__ inline LocalTensor<float> Dp(int slot)
    {
        return FloatAt(DP_BASE + FP_TILE * slot, SLOT_ELEMS);
    }
    __aicore__ inline LocalTensor<float> Dq(int slot)
    {
        return FloatAt(DQ_BASE + FP_TILE * slot, SLOT_ELEMS);
    }
    __aicore__ inline LocalTensor<T> NdQ(int slot = 0)
    {
        return ub.template GetWithOffset<T>(SLOT_ELEMS, Q_BASE + slot * ND_SLOT_BYTES);
    }
    __aicore__ inline LocalTensor<T> NdDo(int slot = 0)
    {
        return ub.template GetWithOffset<T>(SLOT_ELEMS, DO_BASE + slot * ND_SLOT_BYTES);
    }
    __aicore__ inline LocalTensor<float> Lse(int slot)
    {
        return FloatAt(LSE_BASE + slot * STAT_BYTES, M * 8);
    }
    __aicore__ inline LocalTensor<float> Di(int slot)
    {
        return FloatAt(DI_BASE + slot * STAT_BYTES, M * 8);
    }
    __aicore__ inline LocalTensor<int32_t> Limits(int slot)
    {
        return ub.template GetWithOffset<int32_t>(M * 8, LIMIT_BASE + slot * STAT_BYTES);
    }

    __aicore__ inline LocalTensor<T> Q(int slot)
    {
        return L1Slot(slot);
    }
    __aicore__ inline LocalTensor<T> Do(int slot)
    {
        return L1Slot(2 + slot);
    }
    __aicore__ inline LocalTensor<T> P(int slot)
    {
        return L1Slot(4 + slot);
    }
    __aicore__ inline LocalTensor<T> Ds(int slot)
    {
        return L1Slot(6 + slot);
    }
    __aicore__ inline LocalTensor<T> K()
    {
        return l1.template GetWithOffset<T>(N * MAX_D, 8 * SLOT_ELEMS * sizeof(T));
    }
    __aicore__ inline LocalTensor<T> V()
    {
        return l1.template GetWithOffset<T>(N * MAX_D, (8 * SLOT_ELEMS + N * MAX_D) * sizeof(T));
    }

    __aicore__ inline void InitStages()
    {
        SetFlag<HardEvent::MTE3_V>(INPUT_NZ_FREE);
        SetFlag<HardEvent::MTE3_V>(PROB_NZ_FREE);
    }
    __aicore__ inline void DrainStages()
    {
        WaitFlag<HardEvent::MTE3_V>(INPUT_NZ_FREE);
        WaitFlag<HardEvent::MTE3_V>(PROB_NZ_FREE);
    }
    __aicore__ inline void StageInputs(int slot, int inputSlot, int rowsPad, int dPad)
    {
        auto qNz = Nz(NZ_BASE), doNz = Nz(NZ_SECOND_BASE);
        WaitFlag<HardEvent::MTE3_V>(INPUT_NZ_FREE);
        PackB16<T>(qNz.GetPhyAddr(), NdQ(inputSlot).GetPhyAddr(), rowsPad);
        Fence<HardEvent::V_MTE3>();
        CopyNz<1>(Q(slot), qNz, rowsPad, dPad);
        // MTE3 can read qNz while Vector writes the other UB region.
        PackB16<T>(doNz.GetPhyAddr(), NdDo(inputSlot).GetPhyAddr(), rowsPad);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        CopyNz<1>(Do(slot), doNz, rowsPad, dPad);
        SetFlag<HardEvent::MTE3_V>(INPUT_NZ_FREE);
    }

    __aicore__ inline void StageProbabilities(int slot, int inputSlot, int rowsPad, int nPad, float scale)
    {
        auto pNz = Nz(P_NZ_BASE), dsNz = Nz(DS_NZ_BASE);
        WaitFlag<HardEvent::MTE3_V>(PROB_NZ_FREE);
        ProbabilityNz<T, GRAD_NZ_PAD_ROWS>(pNz.GetPhyAddr(), dsNz.GetPhyAddr(), Score(slot).GetPhyAddr(),
                                           Dp(slot).GetPhyAddr(), Lse(inputSlot).GetPhyAddr(),
                                           Di(inputSlot).GetPhyAddr(), Limits(inputSlot).GetPhyAddr(), rowsPad, scale);
        Fence<HardEvent::V_MTE3>();
        CopyNz<GRAD_NZ_PAD_ROWS>(P(slot), pNz, rowsPad, nPad);
        CopyNz<GRAD_NZ_PAD_ROWS>(Ds(slot), dsNz, rowsPad, nPad);
        SetFlag<HardEvent::MTE3_V>(PROB_NZ_FREE);
    }

private:
    static constexpr event_t INPUT_NZ_FREE = static_cast<event_t>(EVENT_ID1);
    static constexpr event_t PROB_NZ_FREE = static_cast<event_t>(EVENT_ID2);
    template <uint16_t planePad>
    __aicore__ inline void CopyNz(LocalTensor<T> dst, LocalTensor<T> src, int rowsPad, int colsPad)
    {
        if constexpr (planePad == 0) {
            DataCopy(dst, src, rowsPad * colsPad);
        } else {
            // Skip the UB padding between planes. Keep L1 tightly packed.
            DataCopyParams cp{static_cast<uint16_t>(colsPad / 16), static_cast<uint16_t>(rowsPad), planePad, 0};
            DataCopy(dst, src, cp);
        }
    }
    __aicore__ inline LocalTensor<T> Nz(uint32_t offset)
    {
        return ub.template GetWithOffset<T>(NZ_BYTES / sizeof(T), offset);
    }
    __aicore__ inline LocalTensor<float> FloatAt(int off, int size)
    {
        return ub.template GetWithOffset<float>(size, off);
    }
    __aicore__ inline LocalTensor<T> L1Slot(int i)
    {
        return l1.template GetWithOffset<T>(SLOT_ELEMS, i * SLOT_ELEMS * sizeof(T));
    }
    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> l1;
};
} // namespace Gsag92
