// Packaged r11 defaults: identical to the measured optimization profile.
#ifndef CRA_QROW64_KS_WINDOW_ENABLE
#define CRA_QROW64_KS_WINDOW_ENABLE 1
#endif
#ifndef CRA_QROW64_FIXCFG_REUSE_ENABLE
#define CRA_QROW64_FIXCFG_REUSE_ENABLE 1
#endif
#ifndef CRA_QROW64_V20_ENABLE
#define CRA_QROW64_V20_ENABLE 1
#endif
#ifndef CRA_FIXPIPE_SCALE_VECTOR_ENABLE
#define CRA_FIXPIPE_SCALE_VECTOR_ENABLE 0
#endif
#ifndef CRA_DENSE64_C0_RING_RAIL_ENABLE
#define CRA_DENSE64_C0_RING_RAIL_ENABLE 1
#endif
#ifndef CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
#define CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE 1
#endif
#ifndef CRA_DENSE64_PPS_STREAM_ENABLE
#define CRA_DENSE64_PPS_STREAM_ENABLE 0
#endif
#ifndef CRA_DENSE64_QK_ADVANCE_ENABLE
#define CRA_DENSE64_QK_ADVANCE_ENABLE 1
#endif
#ifndef CRA_DENSE64_QPHASE_ENABLE
#define CRA_DENSE64_QPHASE_ENABLE 1
#endif
#ifndef CRA_DENSE64_COMPACT_P_ENABLE
#define CRA_DENSE64_COMPACT_P_ENABLE 1
#endif
#ifndef CRA_DENSE64_ORDERED_FIX_ENABLE
#define CRA_DENSE64_ORDERED_FIX_ENABLE 1
#endif
#ifndef CRA_DENSE64_ADDRESS_ABI_ENABLE
#define CRA_DENSE64_ADDRESS_ABI_ENABLE 1
#endif
#ifndef CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE
#define CRA_DENSE64_TRIM_LOOKAHEAD_ENABLE 1
#endif
#ifndef CRA_DENSE64_STATIC_GROUP_ENABLE
#define CRA_DENSE64_STATIC_GROUP_ENABLE 1
#endif
#ifndef CRA_ENTRY_TILING_PREFETCH_ENABLE
#define CRA_ENTRY_TILING_PREFETCH_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#define CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE 1
#endif
#ifndef CRA_KV_PARTIAL_PV_STREAM_ENABLE
#define CRA_KV_PARTIAL_PV_STREAM_ENABLE 1
#endif
#ifndef CRA_TILE_READY_FUSED_PS_ENABLE
#define CRA_TILE_READY_FUSED_PS_ENABLE 1
#endif
#ifndef CRA_KV_OVERLAP_ENABLE
#define CRA_KV_OVERLAP_ENABLE 1
#endif
#ifndef CRA_KV_QUARTER_STREAM_ENABLE
#define CRA_KV_QUARTER_STREAM_ENABLE 1
#endif
#ifndef CRA_KV_HALF_PARALLEL_ENABLE
#define CRA_KV_HALF_PARALLEL_ENABLE 1
#endif
#ifndef CRA_TILE_READY_EXECUTOR_ENABLE
#define CRA_TILE_READY_EXECUTOR_ENABLE 1
#endif
#ifndef CRA_PIPELINE_QK_LOOKAHEAD
#define CRA_PIPELINE_QK_LOOKAHEAD 1
#endif
#ifndef CRA_PV_L0AB_ALIAS_ENABLE
#define CRA_PV_L0AB_ALIAS_ENABLE 0
#endif
#ifndef CRA_GMAX_EARLY
#define CRA_GMAX_EARLY 1
#endif
#ifndef CRA_FIXPIPE_AFFINE_ENABLE
#define CRA_FIXPIPE_AFFINE_ENABLE 1
#endif
#ifndef CRA_AFFINE_COEFF_FAST
#define CRA_AFFINE_COEFF_FAST 1
#endif
#ifndef CRA_QK_ORIENTATION_ENABLE
#define CRA_QK_ORIENTATION_ENABLE 1
#endif
#ifndef CRA_TILE_STREAM_ENABLE
#define CRA_TILE_STREAM_ENABLE 1
#endif
#ifndef CRA_PS_STATIC_PAIR_ENABLE
#define CRA_PS_STATIC_PAIR_ENABLE 0
#endif
#ifndef CRA_NEXT_K_STAGE_ENABLE
#define CRA_NEXT_K_STAGE_ENABLE 1
#endif
#ifndef CRA_PS_SEPARATE_VF_ENABLE
#define CRA_PS_SEPARATE_VF_ENABLE 1
#endif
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
 * \file quant_flash_attn_direct_p_softmax.cpp
 * \brief
 */

#include "arch35/quant_flash_attn_direct_p_softmax_template_tiling_key.h"

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/quant_flash_attn_direct_p_softmax_kernel_dn.h"
#include "arch35/quant_flash_attn_direct_p_softmax_block_cube_dn.h"
#include "arch35/quant_flash_attn_direct_p_softmax_block_vector_dn.h"
#include "arch35/cra_latest_fd_adapter.h"
#if CRA_ENTRY_TILING_PREFETCH_ENABLE
#include "arch35/cra_entry_tiling_prefetch.h"
#endif
#endif

using namespace optiling;
using namespace AscendC;
#if defined(CRA_STAGE_DEBUG_CAPTURE) && CRA_STAGE_DEBUG_CAPTURE
#error CRA_STAGE_DEBUG_CAPTURE is a direct-probe test sink; registered operators must use the native diagnostic sink
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
using namespace QFA_DIRECT_P_SOFTMAX_KERNEL;
#endif

template <uint8_t Q_OUT_LAYOUT_T>
__aicore__ inline constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT GetQueryLayout()
{
    static_assert((Q_OUT_LAYOUT_T == LAYOUT_ENUM_BSND) || (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD) ||
                      (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD_BSND) || (Q_OUT_LAYOUT_T == LAYOUT_ENUM_TND),
                  "Get Query Layout fail, Q_OUT_LAYOUT_T is incorrect");
    if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BSND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND;
    } else if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD || Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD_BSND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD;
    } else if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_TND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::TND;
    }
}

template <uint8_t Q_OUT_LAYOUT_T>
__aicore__ inline constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT GetOutLayout()
{
    static_assert((Q_OUT_LAYOUT_T == LAYOUT_ENUM_BSND) || (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD) ||
                      (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD_BSND) || (Q_OUT_LAYOUT_T == LAYOUT_ENUM_TND),
                  "Get AttnOut Layout fail, Q_OUT_LAYOUT_T is incorrect");
    if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BSND || Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD_BSND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND;
    } else if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_BNSD) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD;
    } else if constexpr (Q_OUT_LAYOUT_T == LAYOUT_ENUM_TND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::TND;
    }
}

template <uint8_t Q_OUT_LAYOUT_T, uint8_t KV_STORAGE_MODE>
__aicore__ inline constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT GetKvLayout()
{
    static_assert((KV_STORAGE_MODE == KV_STORAGE_MODE_CONTINUE) || (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BSND) ||
                      (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BNSD),
                  "Get Key/Value Layout fail, KV_STORAGE_MODE is incorrect");
    if constexpr (KV_STORAGE_MODE == KV_STORAGE_MODE_CONTINUE) {
        return GetQueryLayout<Q_OUT_LAYOUT_T>();
    } else if constexpr (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BSND) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND; // block内的格式类似于BSND
    } else if constexpr (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BNSD) {
        return QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD; // block内的格式类似于BNSD
    }
}

template <uint8_t KV_STORAGE_MODE>
__aicore__ inline constexpr bool IsPageAttention()
{
    static_assert((KV_STORAGE_MODE == KV_STORAGE_MODE_CONTINUE) || (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BSND) ||
                      (KV_STORAGE_MODE == KV_STORAGE_MODE_PA_BNSD),
                  "Get PAGE_ATTENTION flag fail, KV_STORAGE_MODE is incorrect");
    return (KV_STORAGE_MODE != KV_STORAGE_MODE_CONTINUE);
}

template <uint8_t Q_OUT_LAYOUT_T, uint8_t KV_STORAGE_MODE, bool HAS_MASK>
__global__ __aicore__ void quant_flash_attn_direct_p_softmax(
    __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* q_descale,
    __gm__ uint8_t* k_descale, __gm__ uint8_t* v_descale, __gm__ uint8_t* blockTable, __gm__ uint8_t* pScale,
    __gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* cuSeqlensKv, __gm__ uint8_t* sequsedQ, __gm__ uint8_t* sequsedKv,
    __gm__ uint8_t* learnableSink, __gm__ uint8_t* attnMask, __gm__ uint8_t* metadata, __gm__ uint8_t* attnOut,
    __gm__ uint8_t* softmaxLse, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(QuantFlashAttnDirectPSoftmaxTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)pScale;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && (ORIG_DTYPE_Q == DT_FLOAT4_E2M1) && \
    (ORIG_DTYPE_Q_DESCALE == DT_FLOAT8_E8M0) && (ORIG_DTYPE_ATTN_OUT == DT_BF16)
    InitSocState();
#if CRA_ENTRY_TILING_PREFETCH_ENABLE
    PrefetchEntryBaseTiling(tiling);
#endif
    // baseTiling is the first member of the host's plain tiling structure.
    // Copy exactly the same base data as the measured direct entry without
    // depending on a generated GET_TILING_DATA_MEMBER compatibility macro.
    static_assert(__builtin_offsetof(QuantFlashAttnDirectPSoftmaxTilingData, baseTiling) == 0,
                  "Registered tiling base offset changed");
    static_assert(sizeof(FlashAttnTilingData) % sizeof(uint32_t) == 0,
                  "Registered tiling base must contain complete words");
    FlashAttnTilingData baseTilingIn;
    for (uint32_t word = 0; word < sizeof(baseTilingIn) / sizeof(uint32_t); ++word) {
        reinterpret_cast<uint32_t*>(&baseTilingIn)[word] = reinterpret_cast<__gm__ uint32_t*>(tiling)[word];
    }
    const FlashAttnTilingData* __restrict tilingData = &baseTilingIn;

    using QFA_T = QFAType<fp4x2_e2m1_t, fp8_e8m0_t, bfloat16_t, IsPageAttention<KV_STORAGE_MODE>(),
                          GetQueryLayout<Q_OUT_LAYOUT_T>(), GetKvLayout<Q_OUT_LAYOUT_T, KV_STORAGE_MODE>(),
                          GetOutLayout<Q_OUT_LAYOUT_T>(), HAS_MASK>;
    if (CraUseLatestFd<QFA_T>(metadata, tilingData, learnableSink)) {
        CraLatestFdArguments args{query,         key,        value,       q_descale, k_descale, v_descale,
                                  blockTable,    cuSeqlensQ, cuSeqlensKv, sequsedQ,  sequsedKv, attnMask,
                                  learnableSink, softmaxLse, attnOut,     workspace, metadata,  tilingData};
        RunCraLatestFd<QFA_T>(args);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    using CubBlock = QuantFlashAttnDirectPSoftmaxBlockCubeDn<QFA_T>;
    using VectorBlock = QuantFlashAttnDirectPSoftmaxBlockVectorDn<QFA_T>;
    QuantFlashAttnDirectPSoftmaxKernelDn<QFA_T, CubBlock, VectorBlock> op;
    op.Init(query, key, value, q_descale, k_descale, v_descale, blockTable, cuSeqlensQ, cuSeqlensKv, sequsedQ,
            sequsedKv, attnMask, learnableSink, softmaxLse, attnOut, workspace, metadata, tilingData);
    op.Process();
    PipeBarrier<PIPE_ALL>();
#endif
}
