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

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 3510
#endif
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include <type_traits>

namespace KdaFwdH::Arch35 {
using namespace AscendC;

// The same fixed 128-dimensional resources are used for every valid public D.
// Packed copies and MMAD share the tile layout used by FwdH and Finalize.
template <typename T>
class ChunkKdaFwdCubeTile {
    using Arch = Catlass::Arch::Ascend950;
    using RM = Catlass::layout::RowMajor;
    using CM = Catlass::layout::ColumnMajor;
    static constexpr uint32_t DIM = 128;
    static constexpr uint32_t L1_OPERAND_COUNT = 2;
    static constexpr uint32_t OPERAND_BYTES = DIM * DIM * sizeof(T);

public:
    __aicore__ explicit inline ChunkKdaFwdCubeTile(TPipe& pipe)
    {
        pipe.InitBuffer(l1Buf_, L1_OPERAND_COUNT * OPERAND_BYTES);
        pipe.InitBuffer(l0ABuf_, OPERAND_BYTES);
        pipe.InitBuffer(l0BBuf_, OPERAND_BYTES);
        pipe.InitBuffer(l0CBuf_, DIM * DIM * sizeof(float));
    }

    template <HardEvent E>
    __aicore__ static inline void Sync()
    {
        auto id = GetTPipePtr()->AllocEventID<E>();
        SetFlag<E>(id);
        WaitFlag<E>(id);
        GetTPipePtr()->ReleaseEventID<E>(id);
    }

    template <bool TransA, bool TransB, bool InitC>
    __aicore__ inline void ComputeProduct(GM_ADDR a, GM_ADDR b, int64_t aOffset, int64_t bOffset, uint32_t m,
                                          uint32_t n, uint32_t k, uint32_t strideA, uint32_t strideB)
    {
        using LA = std::conditional_t<TransA, CM, RM>;
        using LB = std::conditional_t<TransB, CM, RM>;
        using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, T, LA, T, LB, float, RM>;
        using L1A = typename Copy::LayoutTagL1A;
        using L1B = typename Copy::LayoutTagL1B;
        using L0A = typename Copy::LayoutTagL0A;
        using L0B = typename Copy::LayoutTagL0B;
        GlobalTensor<T> ga;
        GlobalTensor<T> gb;
        ga.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        gb.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        auto gma = tla::MakeTensor(ga[aOffset], tla::MakeLayout<T, LA>(TransA ? strideA : m, TransA ? k : strideA),
                                   Catlass::Arch::PositionGM{});
        auto gmb = tla::MakeTensor(gb[bOffset], tla::MakeLayout<T, LB>(TransB ? strideB : k, TransB ? n : strideB),
                                   Catlass::Arch::PositionGM{});
        auto blockA = GetTile(gma, tla::MakeCoord(0, 0), tla::MakeShape(m, k));
        auto blockB = GetTile(gmb, tla::MakeCoord(0, 0), tla::MakeShape(k, n));
        auto l1a = l1Buf_.Get<T>();
        auto l1b = l1a[DIM * DIM];
        // Complete fractals are fully overwritten by GM-to-L1 copies.
        // Short token tiles still need their unused fractal lanes defined.
        if (((m | n | k) & 15U) != 0) {
            InitConstValue(l1a.template ReinterpretCast<uint32_t>(),
                           InitConstValueParams<uint32_t>(1, OPERAND_BYTES / 32, 0, 0U));
            InitConstValue(l1b.template ReinterpretCast<uint32_t>(),
                           InitConstValueParams<uint32_t>(1, OPERAND_BYTES / 32, 0, 0U));
            PipeBarrier<PIPE_MTE2>();
        }
        auto a1 = tla::MakeTensor(l1a, tla::MakeLayout<T, L1A>(m, k), Catlass::Arch::PositionL1{});
        auto b1 = tla::MakeTensor(l1b, tla::MakeLayout<T, L1B>(k, n), Catlass::Arch::PositionL1{});
        typename Copy::template CopyGmToL1A<decltype(blockA)>{}(a1, blockA);
        typename Copy::template CopyGmToL1B<decltype(blockB)>{}(b1, blockB);
        Sync<HardEvent::MTE2_MTE1>();
        auto a0 = tla::MakeTensor(l0ABuf_.Get<T>(), tla::MakeLayout<T, L0A>(m, k), Catlass::Arch::PositionL0A{});
        auto b0 = tla::MakeTensor(l0BBuf_.Get<T>(), tla::MakeLayout<T, L0B>(k, n), Catlass::Arch::PositionL0B{});
        auto c0 = tla::MakeTensor(l0CBuf_.Get<float>(), tla::MakeLayoutL0C(m, n), Catlass::Arch::PositionL0C{});
        // Catlass's hardware-copy coordinates are runtime integers. Passing
        // MakeTensor's default C<0> coordinates directly is not supported.
        auto tileA1 = GetTile(a1, tla::MakeCoord(0U, 0U), tla::MakeShape(m, k));
        auto tileB1 = GetTile(b1, tla::MakeCoord(0U, 0U), tla::MakeShape(k, n));
        auto tileA0 = GetTile(a0, tla::MakeCoord(0U, 0U), tla::MakeShape(m, k));
        auto tileB0 = GetTile(b0, tla::MakeCoord(0U, 0U), tla::MakeShape(k, n));
        typename Copy::CopyL1ToL0A{}(tileA0, tileA1);
        typename Copy::CopyL1ToL0B{}(tileB0, tileB1);
        Sync<HardEvent::MTE1_M>();
        using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, T, L1A>;
        Mmad{}(c0, tileA0, tileB0, m < 16 ? 16 : m, n, k, InitC, 0);
        // Product calls may accumulate into C. Retire reads before reusing A/B/L1.
        Sync<HardEvent::M_MTE1>();
        Sync<HardEvent::MTE1_MTE2>();
    }

    template <typename Out>
    __aicore__ inline void Store(GM_ADDR dst, int64_t offset, uint32_t rows, uint32_t columns, uint32_t stride)
    {
        Sync<HardEvent::M_FIX>();
        GlobalTensor<Out> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(dst));
        auto c = l0CBuf_.Get<float>();
        FixpipeParamsV220 params(columns, rows, (rows + 15) / 16 * 16, stride, false);
        if constexpr (std::is_same<Out, bfloat16_t>::value) {
            params.quantPre = QuantMode_t::F322BF16;
        } else if constexpr (std::is_same<Out, half>::value) {
            params.quantPre = QuantMode_t::F322F16;
        }
        Fixpipe<Out, float, CFG_ROW_MAJOR>(output[offset], c, params);
        Sync<HardEvent::FIX_M>();
    }

private:
    TBuf<TPosition::A1> l1Buf_;
    TBuf<TPosition::A2> l0ABuf_;
    TBuf<TPosition::B2> l0BBuf_;
    TBuf<TPosition::CO1> l0CBuf_;
};
} // namespace KdaFwdH::Arch35
