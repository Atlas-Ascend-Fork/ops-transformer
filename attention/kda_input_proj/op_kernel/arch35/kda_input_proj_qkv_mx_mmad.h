/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef KDA_INPUT_PROJ_QKV_MX_MMAD_H
#define KDA_INPUT_PROJ_QKV_MX_MMAD_H

#include "blaze/gemm/tile/tile_trait.h"

// This overload must be declared before the Blaze MX block is included. It applies
// only to the MX atom used in this kernel translation unit; Blaze and CANN stay unchanged.
// The atom's operation type and params are CANN-version-dependent; validate after upgrades.
namespace asc::te {
using KdaMxMmadAtom = mmad_atom<mmad_traits<mmad_op_with, Blaze::Gemm::Tile::MmadTraitMX>>;

template <typename CTensor, typename ATensor, typename BTensor>
__aicore__ inline void mmad(const KdaMxMmadAtom& atom, const CTensor& c, const ATensor& a, const BTensor& b)
{
    atom.call(c, a, b);
    if (atom.params.unit_flag != unit_flag_mode::enable_update) {
        AscendC::PipeBarrier<PIPE_M>();
    }
}

template <typename CTensor, typename ATensor, typename BTensor, typename BiasTensor>
__aicore__ inline void mmad(const KdaMxMmadAtom& atom, const CTensor& c, const ATensor& a, const BTensor& b,
                            const BiasTensor& bias)
{
    atom.call(c, a, b, bias);
    if (atom.params.unit_flag != unit_flag_mode::enable_update) {
        AscendC::PipeBarrier<PIPE_M>();
    }
}
} // namespace asc::te

#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#endif
