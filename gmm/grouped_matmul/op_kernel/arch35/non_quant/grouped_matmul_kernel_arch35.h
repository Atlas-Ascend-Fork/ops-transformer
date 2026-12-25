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
 * \file grouped_matmul_kernel_arch35.h
 * \brief Non-quant grouped matmul outer kernel implemented with Tensor API.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/epilogue/block/block_epilogue_gelu_fixpipe.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_mmad_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"
#include "../grouped_matmul_tiling_data_apt.h"

using GMMNoQuantTilingData = GroupedMatmulTilingData::GMMNoQuantTilingData;

namespace GROUPED_MATMUL {

enum class GmmActMode : uint8_t {
    NONE = 0,
    RELU = 1,
    GELU_TANH = 2,
};

template <typename LayoutA, typename LayoutB, GmmActMode ActMode = GmmActMode::NONE>
__aicore__ inline void GroupedMatMulKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR groupList, GM_ADDR y,
                                           GM_ADDR tiling)
{
    constexpr bool enableGelu = (ActMode == GmmActMode::GELU_TANH);
    constexpr bool enableRelu = (ActMode == GmmActMode::RELU);
    constexpr uint64_t fusedOpType = enableRelu ? Blaze::Gemm::OP_TYPE_RELU : Blaze::Gemm::OP_TYPE_EMPTY;

    GET_TILING_DATA_MEMBER(GMMNoQuantTilingData, gmmNoQuantParam, gmm, tiling);
    GET_TILING_DATA_MEMBER(GMMNoQuantTilingData, mmTilingData, mm, tiling);

    using AType = DTYPE_X;
    using BType = DTYPE_X;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_BIAS;
    using EpilogueInputType = AscendC::Std::conditional_t<enableGelu, float, CType>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BasicDispatchPolicy =
        Blaze::Gemm::MatmulMultiBlockBasic<0, fusedOpType, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                           Blaze::Gemm::MatmulOutputMode::OVERWRITE>;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    constexpr auto GELU_FIXPIPE_MODEL = Blaze::Gemm::ND_ALIG_1V1_FIXPIPE;
#else
    constexpr auto GELU_FIXPIPE_MODEL = Blaze::Gemm::ND_ALIG_1V2_FIXPIPE;
#endif
    using GeluDispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<GELU_FIXPIPE_MODEL, Blaze::Gemm::OP_TYPE_GELU,
                                                                        Blaze::Gemm::KernelGroupedMmadNoQuant>;
    using DispatchPolicy = AscendC::Std::conditional_t<enableGelu, GeluDispatchPolicy, BasicDispatchPolicy>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue =
        AscendC::Std::conditional_t<enableGelu,
                                    Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe<CType, EpilogueInputType>,
                                    Blaze::Epilogue::Block::BlockEpilogueEmpty>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using GroupedMatmulKernel =
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename GroupedMatmulKernel::Params;

    constexpr uint32_t nTailAlign =
        BlockMmad::WEIGHT_NZ_FORMAT ? static_cast<uint32_t>(asc::te::c0_element<BType>) : 1U;
    const ProblemShape problemShape{mm.M, mm.N, mm.Ka, 1};
    const typename GroupedMatmulKernel::GMMTiling gmmParams{gmm.groupNum, gmm.groupType,      gmm.groupListType,
                                                            gmm.singleX,  gmm.singleWeight,   gmm.singleY,
                                                            gmm.hasBias,  gmm.weightNoL2Cache};
    const BlockScheduler::Params schedulerParams{mm.mL1,
                                                 mm.nL1,
                                                 gmm.mTailCnt,
                                                 gmm.nTailCnt,
                                                 1U,
                                                 nTailAlign,
                                                 gmm.groupType,
                                                 gmm.groupNum,
                                                 mm.M,
                                                 gmm.singleX == 1,
                                                 gmm.singleWeight == 1,
                                                 gmm.singleY == 1,
                                                 BlockMmad::TRANS_B,
                                                 BlockMmad::WEIGHT_NZ_FORMAT,
                                                 sizeof(BType),
                                                 gmm.groupListType};

    const auto biasAddr = gmm.hasBias == 0 ? nullptr : bias;
    const auto mL1 = static_cast<uint64_t>(mm.mL1);
    const auto nL1 = static_cast<uint64_t>(mm.nL1);
    const auto kL1 = static_cast<uint64_t>(mm.kL1);
    const auto baseM = static_cast<uint32_t>(mm.baseM);
    const auto baseK = static_cast<uint32_t>(mm.baseK);
    GroupedMatmulKernel kernel;
    if constexpr (enableGelu) {
        // GELU sends the full L1 width to Fixpipe using a single L0C stage.
        const Params params{problemShape,
                            {x, weight, y, biasAddr, groupList, nullptr, static_cast<uint64_t>(mm.Ka), mL1, nL1, kL1,
                             baseM, static_cast<uint32_t>(mm.nL1), baseK, 2U, 1U, gmm.splitM,
                             BlockEpilogue::UB_BUFFER_DEPTH, 0U, BlockEpilogue::ROW_PITCH_GRANULARITY}, // mmParams
                            {},
                            schedulerParams,
                            gmmParams};
        kernel(params);
    } else {
        // Basic GMM uses the host-selected L0 width and buffering depth.
        const Params params{
            problemShape,
            {x, weight, y, biasAddr, groupList, nullptr, mL1, nL1, kL1, baseM, static_cast<uint32_t>(mm.baseN), baseK,
             2U, static_cast<uint16_t>(mm.dbL0C), nullptr}, // mmParams
            {},
            schedulerParams,
            gmmParams};
        kernel(params);
    }
}

} // namespace GROUPED_MATMUL
