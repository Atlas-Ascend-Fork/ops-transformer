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
 * \file grouped_matmul_swiglu_kernel_arch35.h
 * \brief Non-quantized grouped matmul with a direct FP16 or BF16 SwiGLU epilogue.
 */

#pragma once

#include "kernel_operator_list_tensor_intf.h"
#include "blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"
#include "../grouped_matmul_tiling_data_apt.h"

namespace GROUPED_MATMUL {

template <typename LayoutA, typename LayoutB, uint64_t L0COutModel>
__aicore__ inline void GroupedMatMulSwigluKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y,
                                                 const GroupedMatmulTilingData::GMMNoQuantSwigluTilingData& tiling)
{
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<L0COutModel, Blaze::Gemm::OP_TYPE_SWIGLU,
                                                                    Blaze::Gemm::KernelGroupedMmadNoQuant>;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, DTYPE_X, LayoutA, DTYPE_X, LayoutB, DTYPE_Y,
                                                    LayoutC, float, asc::te::nd_ext_layout_ptn>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<DTYPE_Y, float, void, true>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using ProblemShape = BlockScheduler::ProblemShape;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename Kernel::Params;

    const auto& gmm = tiling.gmmTilingData.gmmNoQuantParam;
    const auto& mm = tiling.gmmTilingData.mmTilingData;
    AscendC::ListTensorDesc weights(reinterpret_cast<__gm__ void*>(weight));
    const auto weightAddr = reinterpret_cast<GM_ADDR>(weights.GetDataPtr<DTYPE_X>(0));
    const auto outputTileN = mm.nL1 / static_cast<int32_t>(Blaze::Gemm::SWIGLU_BRANCH_COUNT);
    const typename BlockEpilogue::Params epilogueParams{y,
                                                        nullptr,
                                                        static_cast<uint32_t>(mm.mL1),
                                                        static_cast<uint32_t>(mm.nL1),
                                                        0U,
                                                        tiling.swigluMode,
                                                        tiling.clampLimit,
                                                        tiling.gluAlpha,
                                                        tiling.gluBias};

    // Schedule one output column per pair. Cube and Fixpipe keep both halves at the full L1 width.
    const Params params{{mm.M, mm.N, mm.Ka, 1}, // problemShape
                        {x, weightAddr, nullptr, nullptr, groupList, nullptr, 0U, static_cast<uint64_t>(mm.mL1),
                         static_cast<uint64_t>(mm.nL1), static_cast<uint64_t>(mm.kL1), static_cast<uint32_t>(mm.baseM),
                         static_cast<uint32_t>(mm.nL1), static_cast<uint32_t>(mm.baseK),
                         Blaze::Gemm::DOUBLE_BUFFER_COUNT, 1U, gmm.splitM, 1U}, // mmParams
                        epilogueParams,
                        {mm.mL1, outputTileN, gmm.mTailCnt, gmm.nTailCnt, 1U, 1U, gmm.groupType, gmm.groupNum, mm.M,
                         gmm.singleX == 1, gmm.singleWeight == 1, gmm.singleY == 1, BlockMmad::TRANS_B,
                         BlockMmad::WEIGHT_NZ_FORMAT, sizeof(DTYPE_X), gmm.groupListType}, // schedulerParams
                        {gmm.groupNum, gmm.groupType, gmm.groupListType, gmm.singleX, gmm.singleWeight, gmm.singleY,
                         gmm.hasBias, gmm.weightNoL2Cache}}; // gmmParams
    Kernel kernel;
    kernel(params);
}

} // namespace GROUPED_MATMUL
