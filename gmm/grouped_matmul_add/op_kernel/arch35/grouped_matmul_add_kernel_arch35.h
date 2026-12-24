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
 * \file grouped_matmul_add_kernel_arch35.h
 * \brief Grouped matmul add outer kernel implemented with Tensor API.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/epilogue/block/block_epilogue_inplace_add.h"
#include "blaze/gemm/block/block_mmad_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"
#include "grouped_matmul_add_tiling_data.h"

namespace GroupedMatmulAdd {

template <typename LayoutA, typename LayoutB, bool useUbAdd = false>
__aicore__ inline void GroupedMatMulAddKernelImpl(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y,
                                                  GM_ADDR tiling)
{
    GET_TILING_DATA_MEMBER(GmmAddTilingDataParams, gmmAddParams, gmmAddParams, tiling);
    GET_TILING_DATA_MEMBER(GmmAddTilingDataParams, mmTilingData, mmTilingData, tiling);

    using AType = DTYPE_X;
    using BType = DTYPE_X;
    using CType = DTYPE_Y;
    using BiasType = CType;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using LayoutBias = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                                              useUbAdd ? Blaze::Gemm::MatmulOutputMode::INPLACE_ADD_UB :
                                                                         Blaze::Gemm::MatmulOutputMode::INPLACE_ADD>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue = AscendC::Std::conditional_t<useUbAdd, Blaze::Epilogue::Block::BlockEpilogueInplaceAdd,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using GroupedMatmulAddKernel =
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename GroupedMatmulAddKernel::Params;
    using GMMTiling = typename GroupedMatmulAddKernel::GMMTiling;
    using BlockSchedulerParams = typename BlockScheduler::Params;

    const uint64_t baseM = static_cast<uint64_t>(mmTilingData.baseM);
    const uint64_t baseN = static_cast<uint64_t>(mmTilingData.baseN);
    const uint64_t baseK = static_cast<uint64_t>(mmTilingData.baseK);

    constexpr int32_t groupTypeSplitK = 2;
    GMMTiling gmmParams{static_cast<uint32_t>(gmmAddParams.groupNum),
                        groupTypeSplitK, // grouptype
                        static_cast<uint32_t>(gmmAddParams.groupListType),
                        1UL,                           // singleX
                        1UL,                           // singleWeight
                        1UL,                           // singleY
                        0U,                            // hasBias
                        gmmAddParams.weightNoL2Cache}; // weightNoL2Cache（双页表，host 准入）
    constexpr uint32_t nTailAlign =
        BlockMmad::WEIGHT_NZ_FORMAT ? static_cast<uint32_t>(asc::te::c0_element<BType>) : 1U;
    constexpr uint32_t ubTailAlign = useUbAdd ? 16U : 1U; // cube 粒度对齐，防子块错位
    BlockSchedulerParams schedulerParams{static_cast<int32_t>(mmTilingData.mL1),
                                         static_cast<int32_t>(mmTilingData.nL1),
                                         static_cast<uint64_t>(gmmAddParams.mTailCnt),
                                         static_cast<uint64_t>(gmmAddParams.nTailCnt),
                                         ubTailAlign,
                                         useUbAdd ? ubTailAlign : nTailAlign,
                                         groupTypeSplitK,
                                         static_cast<uint32_t>(gmmAddParams.groupNum),
                                         static_cast<int64_t>(mmTilingData.M),
                                         true, // singleX
                                         true, // singleWeight
                                         true, // singleY
                                         BlockMmad::TRANS_B,
                                         BlockMmad::WEIGHT_NZ_FORMAT,
                                         static_cast<uint32_t>(sizeof(BType)),
                                         static_cast<uint32_t>(gmmAddParams.groupListType),
                                         BlockScheduler::MatrixView::Matrix, // matrixView: GMM 输出为普通矩阵视图
                                         false}; // splitM: 遗留兼容字段，UB-add 路径不使用
                                                 // （scheduler 不再有 resetGroupStart 字段：
                                                 // y 为 [g,M,N] 逐组切片，组内归属不相交，
                                                 // 调度器恒走跨组核轮换摊薄尾波负载）

    typename BlockMmad::Params mmParams{x,
                                        weight,
                                        y,
                                        nullptr, // biasGmAddr
                                        groupList,
                                        nullptr, // workspaceGmAddr
                                        static_cast<uint64_t>(mmTilingData.mL1),
                                        static_cast<uint64_t>(mmTilingData.nL1),
                                        static_cast<uint64_t>(mmTilingData.kL1),
                                        static_cast<uint32_t>(baseM),
                                        static_cast<uint32_t>(baseN),
                                        static_cast<uint32_t>(baseK),
                                        2U, // l1Stages
                                        static_cast<uint16_t>(mmTilingData.dbL0C),
                                        nullptr}; // scaleGmAddr

    typename BlockEpilogue::Params epilogueParams{};
    if constexpr (useUbAdd) {
        epilogueParams.baseM = mmTilingData.baseM;
        epilogueParams.baseN = mmTilingData.baseN;
        epilogueParams.buffer = mmTilingData.mL1 / mmTilingData.baseM;
        epilogueParams.addChunkRows = gmmAddParams.addChunkRows;
    }

    ProblemShape problemShape{static_cast<int64_t>(mmTilingData.M), static_cast<int64_t>(mmTilingData.N),
                              static_cast<int64_t>(mmTilingData.Ka), static_cast<int64_t>(1)};
    Params params{problemShape, mmParams, epilogueParams, schedulerParams, gmmParams};
    GroupedMatmulAddKernel kernel;
    kernel(params);
}

} // namespace GroupedMatmulAdd
