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
 * \file gqmm_tensor_api_mx_kernel.h
 * \brief
 */

#ifndef GQMM_TENSOR_API_MX_KERNEL_H
#define GQMM_TENSOR_API_MX_KERNEL_H

#include <cstdint>

#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/gemm/kernel/kernel_qgmm_mx.h"
#include "../../grouped_matmul_utils.h"
#include "../grouped_matmul_tiling_data_apt.h"

using GMMQuantParams = GroupedMatmulTilingData::GMMQuantParams;
using QuantBasicApiMMTiling = GroupedMatmulTilingData::QuantBasicApiMMTiling;

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__aicore__ inline void PreloadMxDescriptor(GM_ADDR addr)
{
    AscendC::GlobalTensor<uint64_t> descriptor;
    descriptor.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(addr));
    AscendC::DataCachePreload(descriptor, 0L);
}
#endif

template <class xType, class wType, class biasType, class scaleType, class ptScaleType, class yType, class xLayout,
          class wLayout, class yLayout, class l0cType>
__aicore__ inline void GmmTensorApiMxKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR groupList,
                                            GM_ADDR perTokenScale, GM_ADDR y, GM_ADDR workspace,
                                            const GMMQuantParams* gmmBaseParamsIn,
                                            const QuantBasicApiMMTiling* mmTilingDataIn)
{
    (void)workspace;
    if ASCEND_IS_AIV {
        return;
    }
    using AType = xType;
    using BType = wType;
    using BiasType = biasType;
    using YType = yType;
    using LayoutA = xLayout;
    using LayoutB = wLayout;
    using LayoutC = yLayout;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    using BlockMmadPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
    const uint32_t minGroupMForHalfN = mmTilingDataIn->minGroupMForHalfN;
#else
    constexpr bool isFp8Pair = Blaze::Gemm::IsFp8E4M3FN<AType>() && Blaze::Gemm::IsFp8E4M3FN<BType>();
    constexpr bool isFp4Pair = Blaze::Gemm::IsFp4E2M1<AType>() && Blaze::Gemm::IsFp4E2M1<BType>();
    // Transposed ND supports both pairs; transposed NZ supports FP8 only.
    constexpr bool splitOutput = AscendC::Std::is_same_v<YType, bfloat16_t> &&
                                 AscendC::Std::is_same_v<LayoutA, asc::te::nd_ext_layout_ptn> &&
                                 (AscendC::Std::is_same_v<LayoutB, asc::te::dn_ext_layout_ptn> ||
                                  (AscendC::Std::is_same_v<LayoutB, asc::te::zn_layout_ptn> && isFp8Pair)) &&
                                 (isFp8Pair || isFp4Pair);
    using BlockMmadPolicy =
        Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMx, false, splitOutput>;
    constexpr uint32_t minGroupMForHalfN = 0;
#endif
    using QgmmBlockMmad = Blaze::Gemm::Block::BlockMmad<BlockMmadPolicy, AType, LayoutA, BType, LayoutB, YType, LayoutC,
                                                        BiasType, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using QgmmKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, QgmmBlockMmad, BlockEpilogue, BlockScheduler>;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    if constexpr (splitOutput && AscendC::Std::is_same_v<LayoutB, asc::te::zn_layout_ptn>) {
        // Keep consecutive descriptor preloads within the four-call recommendation.
        if (groupList != nullptr) {
            PreloadMxDescriptor(groupList);
        }
        PreloadMxDescriptor(x);
        PreloadMxDescriptor(weight);
        PreloadMxDescriptor(scale);
    }
#endif
    typename QgmmKernel::Params params{};
    auto& tiling = params.gmmParams;
    tiling.groupNum = static_cast<uint32_t>(gmmBaseParamsIn->groupNum);
    tiling.m = static_cast<int64_t>(mmTilingDataIn->m);
    tiling.n = static_cast<int64_t>(mmTilingDataIn->n);
    tiling.k = static_cast<int64_t>(mmTilingDataIn->k);
    tiling.baseM = static_cast<uint32_t>(mmTilingDataIn->baseM);
    tiling.baseN = static_cast<uint32_t>(mmTilingDataIn->baseN);
    tiling.baseK = static_cast<uint32_t>(mmTilingDataIn->baseK);
    tiling.kAL1 = static_cast<uint32_t>(mmTilingDataIn->kAL1);
    tiling.kBL1 = static_cast<uint32_t>(mmTilingDataIn->kBL1);
    tiling.scaleKAL1 = static_cast<uint32_t>(mmTilingDataIn->scaleKAL1);
    tiling.scaleKBL1 = static_cast<uint32_t>(mmTilingDataIn->scaleKBL1);
    tiling.isBias = static_cast<uint8_t>(mmTilingDataIn->isBias);
    tiling.dbL0C = static_cast<uint8_t>(mmTilingDataIn->dbL0C);
    tiling.l1BufferStage = static_cast<uint8_t>(mmTilingDataIn->l1BufferStage);
    tiling.groupType = static_cast<int8_t>(gmmBaseParamsIn->groupType);
    tiling.groupListType = static_cast<uint8_t>(gmmBaseParamsIn->groupListType);
    tiling.singleW = static_cast<uint8_t>(gmmBaseParamsIn->singleW);
    tiling.minGroupMForHalfN = minGroupMForHalfN;

    params.problemShape = {tiling.m, tiling.n, tiling.k, static_cast<int64_t>(1)};
    auto& mm = params.mmadParams;
    mm.aGmAddr = reinterpret_cast<GM_ADDR>(GROUPED_MATMUL::GetTensorAddr<AType>(0, x));
    mm.bGmAddr =
        tiling.singleW == 1 ? reinterpret_cast<GM_ADDR>(GROUPED_MATMUL::GetTensorAddr<BType>(0, weight)) : weight;
    mm.cGmAddr = reinterpret_cast<GM_ADDR>(GROUPED_MATMUL::GetTensorAddr<YType>(0, y));
    mm.biasGmAddr =
        tiling.isBias == 1 ? reinterpret_cast<GM_ADDR>(GROUPED_MATMUL::GetTensorAddr<BiasType>(0, bias)) : nullptr;
    mm.scaleAGmAddr = perTokenScale;
    using ScaleBType = Blaze::Gemm::MxScaleType<BType>;
    mm.scaleBGmAddr =
        tiling.singleW == 1 ? reinterpret_cast<GM_ADDR>(GROUPED_MATMUL::GetTensorAddr<ScaleBType>(0, scale)) : scale;
    params.groupListGmAddr = groupList;

    QgmmKernel gmm;
    gmm(params);
}

#endif
