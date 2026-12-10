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
 * \file grouped_matmul_tensor_api_swiglu_quant_v2_a8w4_kernel.h
 * \brief Tensor API entry for A8W4 WNZ: expand weights and assemble the integer Blaze SwiGLU kernel.
 */

#ifndef GROUPED_MATMUL_TENSOR_API_SWIGLU_QUANT_V2_A8W4_KERNEL_H
#define GROUPED_MATMUL_TENSOR_API_SWIGLU_QUANT_V2_A8W4_KERNEL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/block/block_mmad_a8w8_mix.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/kernel/kernel_qgmm_swiglu_mix.h"
#include "blaze/epilogue/block/block_epilogue_dequant_swiglu.h"
#include "blaze/epilogue/block/block_epilogue_per_token_quant.h"
#include "../../../grouped_matmul/op_kernel/arch35/int4_weight_to_int8_preprocess.h"
#include "grouped_matmul_swiglu_quant_v2_tensor_api_tiling_data.h"

__aicore__ inline void GmmTensorApiSwigluQuantA8W4Kernel(GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR xScale,
                                                         GM_ADDR groupList, GM_ADDR y, GM_ADDR yScale,
                                                         GM_ADDR workspace, GM_ADDR tiling, AscendC::TPipe* pipe)
{
    GET_TILING_DATA_WITH_STRUCT(GroupedMatmulSwigluQuantV2KGroup::GroupedMatmulSwigluQuantV2KGroupTilingData, data,
                                tiling);
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::nz_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using Policy =
        Blaze::Gemm::MatmulWithScaleMix<Blaze::Gemm::NONE_FULL_LOAD_MODE, false, Blaze::Gemm::KernelGmmSwiGluMix, 0>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, int8_t, LayoutA, AscendC::Std::tuple<int8_t, uint64_t>, LayoutB,
                                               int32_t, LayoutC, int32_t, LayoutC>;
    using Stages = AscendC::Std::tuple<Blaze::Epilogue::Block::BlockEpilogueDequantSwiglu,
                                       Blaze::Epilogue::Block::BlockEpiloguePerTokenQuant>;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<typename Mmad::ProblemShape, Mmad, Stages,
                                                      Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;
    using WeightPreprocess = GROUPED_MATMUL::INT4_PREPROCESS::Int4WeightToInt8Preprocess<LayoutB>;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    GM_ADDR expanded = userWorkspace;
    GM_ADDR swiglu =
        userWorkspace + GroupedMatmulSwigluQuantV2KGroup::CalcSwigluWorkspaceOffset(data.groupNum, data.k, data.n);
    // This loop only expands external TensorList entries. All GEMM scheduling is in the library.
    const uint32_t iterations = data.singleWeight ? 1 : data.groupNum;
    AscendC::ListTensorDesc weightList(reinterpret_cast<__gm__ void*>(weight));
    for (uint32_t e = 0; e < iterations; ++e) {
        WeightPreprocess::Params weightParams{};
        weightParams.weightGmAddr = reinterpret_cast<GM_ADDR>(weightList.GetDataPtr<AscendC::int4b_t>(e));
        weightParams.workspaceGmAddr = expanded + static_cast<uint64_t>(e) * data.k * data.n;
        weightParams.groupNum = data.singleWeight ? data.groupNum : 1;
        weightParams.n = data.n;
        weightParams.k = data.k;
        weightParams.inputTransposedNz = false;
        weightParams.inputNzC032 = false;
        {
            WeightPreprocess preprocess;
            preprocess(weightParams, pipe);
            if ASCEND_IS_AIV {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
        pipe->Reset();
    }
    AscendC::SyncAll<false>();
    pipe->Reset();
    constexpr uint32_t SWIGLU_BRANCH_COUNT = 2U;
    constexpr uint64_t L1_DOUBLE_BUFFER_NUM = 2UL;
    constexpr int64_t UNUSED_EXPERT_COUNT = 0; // KernelGmmSwiGluMix only reads N and K from params.problemShape.
    const uint32_t branchN = data.n / SWIGLU_BRANCH_COUNT;
    const uint32_t groupK = data.k / data.quantGroupNum;
    typename Kernel::Params params{};
    params.problemShape = {static_cast<int64_t>(data.m), data.n, data.k, UNUSED_EXPERT_COUNT};
    params.mmParams.aGmAddr = x;
    params.mmParams.bGmAddr = expanded;
    params.mmParams.biasGmAddr = nullptr;
    params.mmParams.isBias = false;
    params.mmParams.problemShape = {static_cast<int64_t>(data.m), branchN, groupK, 1};
    params.mmParams.l0TileShape = {data.baseM, data.baseH, data.baseK, 1};
    params.mmParams.kAL1 = data.kAL1;
    params.mmParams.kBL1 = data.kBL1;
    params.mmParams.l1BufferNum = L1_DOUBLE_BUFFER_NUM;
    params.mmParams.enableL0CPingPong = true;
    params.epilogue1Params = {xScale, swiglu, branchN, data.baseM, data.baseH};
    params.epilogue2Params = {swiglu, y, yScale, branchN, branchN, branchN, data.quantRowsPerPass};
    params.groupListGmAddr = groupList;
    params.weightScaleGmAddr =
        data.singleWeight ?
            reinterpret_cast<GM_ADDR>(
                AscendC::ListTensorDesc(reinterpret_cast<__gm__ void*>(weightScale)).GetDataPtr<uint64_t>(0)) :
            weightScale;
    params.groupNum = data.groupNum;
    params.scaleGroups = data.quantGroupNum;
    params.groupListType = data.groupListType;
    params.singleWeight = data.singleWeight;
    Kernel kernel;
    kernel(params);
}

#endif // GROUPED_MATMUL_TENSOR_API_SWIGLU_QUANT_V2_A8W4_KERNEL_H
