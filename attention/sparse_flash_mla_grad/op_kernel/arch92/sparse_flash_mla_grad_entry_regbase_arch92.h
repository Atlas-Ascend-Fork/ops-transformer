/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_grad_entry_regbase_arch92.h
 * \brief
 */

#ifndef SPARSE_FLASH_MLA_GRAD_ENTRY_REGBASE_ARCH92_H_
#define SPARSE_FLASH_MLA_GRAD_ENTRY_REGBASE_ARCH92_H_

#include "sparse_flash_mla_grad_arch92_common.h"

#include "sparse_flash_mla_grad_post_regbase_arch92.h"
#include "sparse_flash_mla_grad_pre_regbase_arch92.h"
#include "kernel_operator.h"

#include "sparse_flash_mla_grad_block_vec_arch92.h"
#include "sparse_flash_mla_grad_block_cube_arch92.h"
#include "sparse_flash_mla_grad_block_cube_kv64_arch92.h"
#include "sparse_flash_mla_grad_kernel_arch92.h"

namespace SfagBaseApi {

template <typename Input, bool IsTnd, S2TemplateType S2, DTemplateType D, bool Ori, bool Cmp, bool OriSparse,
          bool CmpSparse, bool Deterministic>
struct Arch92Main {
    template <KernelPath Path, typename... Args>
    __aicore__ static inline void Run(Args... args)
    {
        using CubeImpl = typename std::conditional<
            PathTraits<Path>::kv64,
            FAGBlockCubeKv64<Input, float, Input, IsTnd, S2, D, Ori, Cmp, OriSparse, CmpSparse, Deterministic, Path>,
            FAGBlockCube<Input, float, Input, IsTnd, S2, D, Ori, Cmp, OriSparse, CmpSparse, Deterministic, Path>>::type;
        using Cube = typename std::conditional<g_coreType == AscendC::AIC, CubeImpl,
                                               FAGBlockCubeDummy<Input, float, Input, IsTnd, S2, D, Ori, Cmp, OriSparse,
                                                                 CmpSparse, Deterministic, Path>>::type;
        using Vec = typename std::conditional<
            g_coreType == AscendC::AIC,
            FAGBlockVecDummy<Input, float, Input, IsTnd, S2, D, Ori, Cmp, OriSparse, CmpSparse, Deterministic, Path>,
            FAGBlockVec<Input, float, Input, IsTnd, S2, D, Ori, Cmp, OriSparse, CmpSparse, Deterministic, Path>>::type;
        SparseFlashMlaGradKernel<Cube, Vec> op;
        op.Init(args...);
        op.Process();
        op.SyncALLCores();
    }

    template <KernelPath Candidate, typename... Args>
    __aicore__ static inline bool TryRun(KernelPath path, Args... args)
    {
        if (path != Candidate) {
            return false;
        }
        Run<Candidate>(args...);
        return true;
    }

    template <uint16_t G, typename... Args>
    __aicore__ static inline void Dispatch(KernelPath path, Args... args)
    {
        if constexpr (S2 == S2TemplateType::Aligned64) {
            static_assert(AscendC::IsSameType<Input, bfloat16_t>::value && !IsTnd && Ori && Cmp && !OriSparse &&
                          !CmpSparse && !Deterministic);
            constexpr KernelPath kvPath = G == 64 ? KernelPath::DENSE_KV64_SPLIT_G : KernelPath::DENSE_KV64;
            Run<kvPath>(args...);
        } else {
            DispatchKv128(path, args...);
        }
    }

    template <typename... Args>
    __aicore__ static inline void DispatchKv128(KernelPath path, Args... args)
    {
        if constexpr (IsTnd && !Deterministic && !Ori && !OriSparse && Cmp && CmpSparse) {
            if constexpr (AscendC::IsSameType<Input, half>::value) {
                if (TryRun<KernelPath::SPARSE_DIRECT_DQ_PRE_DELTA>(path, args...) ||
                    TryRun<KernelPath::SPARSE_DIRECT_DQ_MAIN_DELTA>(path, args...)) {
                    return;
                }
            }
            if (TryRun<KernelPath::SPARSE_SMALL_GROUP_MAIN_DELTA>(path, args...) ||
                TryRun<KernelPath::SPARSE_LARGE_GROUP_MAIN_DELTA>(path, args...)) {
                return;
            }
        }
        if constexpr (OriSparse || CmpSparse) {
            constexpr auto small =
                Deterministic ? KernelPath::DETER_SPARSE_SMALL_GROUP : KernelPath::SPARSE_SMALL_GROUP;
            constexpr auto large =
                Deterministic ? KernelPath::DETER_SPARSE_LARGE_GROUP : KernelPath::SPARSE_LARGE_GROUP;
            if (TryRun<small>(path, args...) || TryRun<large>(path, args...)) {
                return;
            }
        } else if constexpr (Deterministic) {
            if (TryRun<KernelPath::DETER_DENSE_SMALL_GROUP>(path, args...) ||
                TryRun<KernelPath::DETER_DENSE_LARGE_GROUP>(path, args...)) {
                return;
            }
        } else {
            if constexpr (!IsTnd && !Ori && Cmp) {
                if (TryRun<KernelPath::DENSE_LARGE_DKV_PIPE>(path, args...)) {
                    return;
                }
            }
            if constexpr (AscendC::IsSameType<Input, bfloat16_t>::value && !IsTnd && Ori) {
                if constexpr (Cmp) {
                    if (TryRun<KernelPath::DENSE_RESIDENT_DQ>(path, args...) ||
                        TryRun<KernelPath::DENSE_FORWARD_KV>(path, args...)) {
                        return;
                    }
                } else {
                    if (TryRun<KernelPath::SWA_SMALL_GROUP>(path, args...) ||
                        TryRun<KernelPath::SWA_LARGE_GROUP>(path, args...)) {
                        return;
                    }
                }
            }
            if (TryRun<KernelPath::DENSE_SMALL_GROUP>(path, args...)) {
                return;
            }
        }
        Run<KernelPath::DEFAULT>(args...);
    }
};
} // namespace SfagBaseApi

// implementation of kernel function
template <uint8_t inputDType, bool isTnd, uint16_t gTemplateType, uint16_t s2TemplateType, uint16_t dTemplateType,
          bool isOriKVExist, bool isCmpKVExist, bool isOriKVSparse, bool isCmpKVSparse, bool deterministic>
inline __aicore__ void RegbaseSFAG(
    __gm__ uint8_t* query, __gm__ uint8_t* ori_kv, __gm__ uint8_t* cmp_kv, __gm__ uint8_t* d_out, __gm__ uint8_t* out,
    __gm__ uint8_t* ori_sparse_indices, __gm__ uint8_t* cmp_sparse_indices, __gm__ uint8_t* cu_seqlens_q,
    __gm__ uint8_t* cu_seqlens_ori_kv, __gm__ uint8_t* cu_seqlens_cmp_kv, __gm__ uint8_t* seqused_q,
    __gm__ uint8_t* seqused_ori_kv, __gm__ uint8_t* seqused_cmp_kv, __gm__ uint8_t* cmp_residual_kv,
    __gm__ uint8_t* ori_topk_length, __gm__ uint8_t* cmp_topk_length, __gm__ uint8_t* softmax_lse,
    __gm__ uint8_t* sinks, __gm__ uint8_t* metadata, __gm__ uint8_t* dq, __gm__ uint8_t* dori_kv,
    __gm__ uint8_t* dcmp_kv, __gm__ uint8_t* dsinks, __gm__ uint8_t* ori_softmax_l1, __gm__ uint8_t* cmp_softmax_l1,
    __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_data)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    TPipe pipeIn;
    SetMaskNorm();
    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    using fagTiling = optiling::smlag::SparseFlashMlaGradTilingDataRegbase;
    GET_TILING_DATA_WITH_STRUCT(fagTiling, tiling_data_in, tiling_data);
    const optiling::smlag::SparseFlashMlaGradTilingDataRegbase* __restrict tilingData = &tiling_data_in;
#if ORIG_DTYPE_QUERY == DT_FLOAT16 || ORIG_DTYPE_QUERY == DT_BF16
    // A dtype-specific build can instantiate keys for both input types.
    static_assert(inputDType == 0 || inputDType == 1, "Unsupported SMLAG input dtype key");
    using Input = typename std::conditional<inputDType == 0, half, bfloat16_t>::type;
    using Main = SfagBaseApi::Arch92Main<Input, isTnd, S2TemplateType(s2TemplateType), DTemplateType(dTemplateType),
                                         isOriKVExist, isCmpKVExist, isOriKVSparse, isCmpKVSparse, deterministic>;
    using optiling::smlag::KernelPath;
    const KernelPath path = tilingData->baseParams.kernelPath;
    SparseFlashMlaGradPreRegbase<Input, float, isTnd, isOriKVExist, isCmpKVExist, isOriKVSparse, isCmpKVSparse,
                                 deterministic>
        pre;
    pre.Init(user, dsinks, ori_softmax_l1, cmp_softmax_l1, tilingData, &pipeIn);
    pre.Process();
    if constexpr (s2TemplateType == 64) {
        pre.ComputeKv64Delta(d_out, out, user);
    } else if constexpr (!deterministic && (isOriKVSparse || isCmpKVSparse)) {
        if constexpr (inputDType == 0 && isTnd && !isOriKVExist && !isOriKVSparse && isCmpKVExist && isCmpKVSparse) {
            // Unused physical rows and queries with no selected KV never issue a dQ Fixpipe.
            // Clear the actual FP16 destination before the existing all-core Pre/Main fence.
            const auto& p = tilingData->baseParams;
            if (g_coreType == AscendC::AIV && optiling::smlag::WritesSparseDq(path)) {
                const int64_t rows = p.s1 * p.n2 * p.g;
                const int64_t core = AscendC::GetBlockIdx();
                const int64_t first = rows * core / AscendC::GetBlockNum();
                const int64_t end = rows * (core + 1) / AscendC::GetBlockNum();
                if (end > first) {
                    AscendC::GlobalTensor<Input> output;
                    output.SetGlobalBuffer((__gm__ Input*)dq);
                    AscendC::InitOutput<Input>(output[first * p.d], (end - first) * p.d, static_cast<Input>(0));
                }
            }
        }
        if (optiling::smlag::UsesPreDelta(path)) {
            pre.ComputeDelta(d_out, out, user);
        }
    }
    pre.SyncALLCores();
    pipeIn.Destroy();

    TPipe pipeBase;
    Main::template Dispatch<gTemplateType>(path, query, ori_kv, cmp_kv, d_out, out, ori_sparse_indices,
                                           cmp_sparse_indices, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv,
                                           seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv, ori_topk_length,
                                           cmp_topk_length, softmax_lse, sinks, metadata, dq, dori_kv, dcmp_kv, dsinks,
                                           ori_softmax_l1, cmp_softmax_l1, user, tilingData, &pipeBase);
    pipeBase.Destroy();

    TPipe pipePost;
    SparseFlashMlaGradPostRegbase<Input, float, Input, isTnd, isOriKVExist, isCmpKVExist, isOriKVSparse, isCmpKVSparse,
                                  deterministic>
        post;
    post.Init(dq, dori_kv, dcmp_kv, dsinks, user, tilingData, &pipePost);
    post.Process();
#endif
}
#endif // SPARSE_FLASH_MLA_GRAD_ENTRY_REGBASE_ARCH92_H_
