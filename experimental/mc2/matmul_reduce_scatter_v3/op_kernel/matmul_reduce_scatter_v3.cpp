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
 * \file matmul_reduce_scatter_v3.cpp
 * \brief Kernel entry: QuantMatmul + ReduceScatter fusion
 *
 * Flow (INTRA per-sub-block sync, apace/utils/sync.h; flags: fwd=0, ack=1, vec1 domain = id+16):
 *   AIC: Matmul -> L0C->UB fixpipe (DualDst SplitM, FP32, no on-the-fly cast)
 *        -> Sync::NotifyVector(0); Sync::WaitForVector(1) before next tile's fixpipe
 *   AIV: Sync::WaitForCube(0) -> BlockEpilogueAlltoAll:
 *        cast FP32->BF16 (VF) -> Sync::NotifyCube(1 ack) -> AllToAll to peer windows
 *   AIV: SyncAll -> status flag barrier -> ReduceAdd (unchanged)
 *
 * TILING_KEY (TPL 模板实参 TRANSB，见 matmul_reduce_scatter_v3_tiling_key.h):
 *   false: x2 非转置 [K,N]（transB=false）
 *   true : x2 转置   [N,K]（transB=true）
 *   x2 固定为 FRACTAL_NZ 格式，不进 tiling key
 *
 * DTYPE:
 *   TypeA/TypeB/TypeC 取框架按 def 的 DataType 组合逐份编译时注入的
 *   DTYPE_X1/DTYPE_X2/DTYPE_Y 宏（opc 机制，非 TPL）：
 *     DT_FLOAT8_E4M3FN -> fp8_e4m3fn_t, DT_BF16 -> bfloat16_t
 *   x1/x2 均为 e4m3，y 为 bf16/fp16
 */

#include "basic_api/kernel_basic_intf.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
// 注：不包含 blaze/gemm/kernel/kernel_universal.h——新版 ops-tensor 会经它引入
// stock kernel_qbmm_mx.h 的 GemmUniversal 特化，与 apace 的 Mc2QbmmMxUniversal 冲突
#include "apace/block/epilogue/block_epilogue_all_to_all.h"
#include "apace/kernel/fusions/matmul_reduce_scatter/quant_matmul_reduce_scatter_ubmem_impl.h"
#include "apace/tiling/matmul_tiling/quant_matmul_tiling_data.h"
#include "matmul_reduce_scatter_v3_tiling_key.h"

using namespace AscendC;
using namespace Blaze::Gemm;

template <bool TRANSB>
__aicore__ inline void MatmulReduceScatterV3Kernel(GM_ADDR context, GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale,
                                                   GM_ADDR x2Scale, GM_ADDR y, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    using TypeA = DTYPE_X1;
    using TypeB = DTYPE_X2;
    using TypeC = DTYPE_Y;
    using MatmulOutType = float; // L0C->UB fixpipe 落地类型（UB 侧无随路 cast）
    using BiasType = float;

    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    // 右矩阵为 FRACTAL_NZ 格式：转置 [N,K] 用 ZN 布局，非转置 [K,N] 用 NZ 布局
    using LayoutB = AscendC::Std::conditional_t<TRANSB, AscendC::Te::ZNLayoutPtn, AscendC::Te::NZLayoutPtn>;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;

    // L0C2UB_MODE_DUAL_DST_SPLIT_M: L0C 结果经 fixpipe 直写两个 AIV 子核的 UB（M 对半）
    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<0, 0, Blaze::Gemm::KernelMmadWithScaleMx,
                                                          Blaze::Gemm::L0C2UB_MODE_DUAL_DST_SPLIT_M>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, TypeA, LayoutA, TypeB, LayoutB, MatmulOutType,
                                                    LayoutC, BiasType, LayoutC>;
    using BlockScheduler =
        Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>, 0,
                                                             LayoutA, LayoutB, TypeA>;
    using BlockEpilogue = Blaze::Gemm::Block::BlockEpilogueAlltoAll<TypeC, LayoutC>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    using Impl = Apace::QuantMatmulReduceScatterImpl<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelImpl = typename Impl::KernelImpl;

    __gm__ QuantMatmulTilingData* tilingData = (__gm__ QuantMatmulTilingData*)tilingGM;

    const uint64_t M = tilingData->m;
    const uint64_t N = tilingData->n;
    const uint64_t K = tilingData->k;

    (void)workspaceGM; // L0C->UB，中间结果不再落 GM

    typename Impl::Params params;
    params.matmulKernelParams.problemShape =
        ProblemShape{static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K), 1L};
    params.matmulKernelParams.mmadParams = typename BlockMmad::Params{x1, x2, nullptr, nullptr, x1Scale, x2Scale};
    params.matmulKernelParams.l1Params = typename BlockMmad::L1Params{
        static_cast<uint64_t>(tilingData->stepK) * tilingData->baseK, tilingData->scaleKL1, 2};
    params.matmulKernelParams.schParams = typename BlockScheduler::Params{tilingData->baseM,
                                                                          tilingData->baseN,
                                                                          tilingData->mTailTile,
                                                                          tilingData->nTailTile,
                                                                          tilingData->mBaseTailSplitCnt,
                                                                          tilingData->nBaseTailSplitCnt,
                                                                          tilingData->mTailMain,
                                                                          tilingData->nTailMain};
    params.matmulKernelParams.qbmmParams = typename KernelImpl::QBMMTiling{1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           1,
                                                                           0,
                                                                           tilingData->baseM,
                                                                           tilingData->baseN,
                                                                           tilingData->baseK,
                                                                           0,
                                                                           tilingData->dbL0c};
    // epilogue bf16 发送缓冲基址 = 全部 tile 的最大 fp32 slot 尺寸（DualDst 流水布局契约）。
    // 计算接口与布局常量同源，见 BlockEpilogueAlltoAll::CalcUbSlotMaxBytes。
    const uint64_t ubSlotMaxBytes = BlockEpilogue::CalcUbSlotMaxBytes(
        static_cast<uint64_t>(tilingData->baseM), static_cast<uint64_t>(tilingData->mTailTile),
        static_cast<uint64_t>(tilingData->mTailMain), static_cast<uint64_t>(tilingData->baseN),
        static_cast<uint64_t>(tilingData->nTailTile), static_cast<uint64_t>(tilingData->nTailMain));
    __gm__ Apace::AivComm::CommUbmemContextPair* ctxPair =
        reinterpret_cast<__gm__ Apace::AivComm::CommUbmemContextPair*>(context);
    GM_ADDR dataCtx = reinterpret_cast<GM_ADDR>(&ctxPair->dataCtx);
    params.matmulKernelParams.epilogueParams = typename BlockEpilogue::Params{M, N, 0, ubSlotMaxBytes, dataCtx};

    params.yGM = y;
    params.ubmemContext = context;

    Impl impl;
    impl(params);
}

template <bool TRANSB>
__global__ __aicore__ void matmul_reduce_scatter_v3(GM_ADDR context, GM_ADDR x1, GM_ADDR x2, GM_ADDR bias,
                                                    GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR y, GM_ADDR amaxOut,
                                                    GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(QuantMatmulTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMatmulTilingData, tilingData, tilingGM);

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // bias / amaxOut 为接口占位参数（不支持 bias、不产出 amax），kernel 不消费
    MatmulReduceScatterV3Kernel<TRANSB>(context, x1, x2, x1Scale, x2Scale, y, workspaceGM, tilingGM);
}
