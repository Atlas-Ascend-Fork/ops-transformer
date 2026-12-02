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
 * \file mhc_pre_backward_utils.h
 * \brief
 */

#ifndef ASCENDC_MHC_PRE_BACKWARD_UTILS_H
#define ASCENDC_MHC_PRE_BACKWARD_UTILS_H

#include "kernel_operator.h"
#include "mhc_pre_backward_schedule_constants.h"

namespace MhcPreBackwardUtils {

template <typename T>
__aicore__ auto CeilAlign(T a, T b) -> T
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

template <typename T>
__aicore__ auto CeilDiv(T a, T b) -> T
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T>
__aicore__ inline T Min(T lhs, T rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline constexpr uint16_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}

using namespace AscendC;
using MhcPreBackward::BS_BLOCK_SIZE;
using MhcPreBackward::DIRECT_CV_SCRATCH_BYTES;
using MhcPreBackward::MAX_PHI_ACCUMULATION_SLICES;
using MhcPreBackward::UB_MAIN_QUEUE_SLOT_BYTES;
using MhcPreBackward::UB_SMALL_QUEUE_BYTES;

constexpr uint32_t NUMBER_TWO = 2U;
constexpr uint32_t KIBIBYTE = 1024U;
constexpr uint32_t DOUBLE_BUFFER = MhcPreBackward::DOUBLE_BUFFER_COUNT;
constexpr uint32_t ND_BLOCK_SIZE = MhcPreBackward::DIRECT_CV_TILE_COLS;
constexpr uint32_t ALPHA_GRAD_LAST_DIM_SIZE = 3;
constexpr uint32_t ALPHA_GRAD_PADDING = MhcPreBackward::ALPHA_PARTIAL_ELEMENTS;
constexpr uint32_t ALPHA_GRAD_SHAPE_2_OFFSET = 8;
constexpr uint32_t ALPHA_GRAD_SHAPE_3_OFFSET = 16;
constexpr uint32_t ALPHA_RES_GROUP_PARTIAL_OFFSET = 48U;

constexpr uint32_t MAX_D_LEN = 16384;
constexpr uint32_t CEIL_ALIGN_DEFAULT = 32;
constexpr float ONE = 1.0f;
constexpr float ZERO = 0.0f;
constexpr uint32_t MATMUL_WRITE_OFFSET_M = MhcPreBackward::DIRECT_CV_TILE_ROWS;
constexpr uint32_t CROSS_CORE_WAIT_FLAG_C0 = 0x9;
constexpr uint32_t CROSS_CORE_WAIT_FLAG_C1 = 0x8;
// mode-4 的两个 AIV 通道相隔 16；AIC 等待或通知两路，AIV 访问自己的通道。
constexpr uint32_t AIV_SECOND_FLAG_OFFSET = 16U;
// AIV 在 MTE3 发布 READY；AIC 在 MTE2 收齐两路，再通过 COLLECT 汇合所有 AIC。
// AIC 将 MTE2 可见性转交 Scalar 后发布 ACK，AIV 收到 ACK 才复用生产区。
constexpr uint32_t BS_WAVE_READY_FLAG = 12U;
constexpr uint32_t BS_WAVE_COLLECT_FLAG = 11U;
constexpr uint32_t BS_WAVE_ACK_FLAG = 13U;
constexpr uint32_t C0_UB_FREE = 5U;
constexpr uint32_t C0_UB_LAST_FREE = 10U;
constexpr uint32_t V2_TILE_ROWS_PER_AIV = MATMUL_WRITE_OFFSET_M / NUMBER_TWO;
constexpr uint32_t C0_UB_SLOT_COUNT = BS_BLOCK_SIZE / MATMUL_WRITE_OFFSET_M;
__aicore__ inline uint32_t C0UbTileRows()
{
    return MATMUL_WRITE_OFFSET_M;
}
__aicore__ inline uint32_t C0UbSlotBytes()
{
    return C0UbTileRows() * (ND_BLOCK_SIZE / NUMBER_TWO) * sizeof(float);
}
__aicore__ inline uint32_t C0UbFreeFlag(uint32_t slot)
{
    // 5/6/7/10 与 C1 的 0..4、8、C0 ready 的 9 以及 wave/SDK 同步保留的 11..14 分离。
    return slot == C0_UB_SLOT_COUNT - 1U ? C0_UB_LAST_FREE : C0_UB_FREE + slot;
}
// 模式 4 保持两个 AIV 确认彼此独立，与 FlashMLA 一致。
// AIV 访问自己的通道；AIC 显式访问两个半区。
template <pipe_t pipe>
__aicore__ inline void C0WaitFreeSlot(uint32_t slot)
{
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<4, pipe>(C0UbFreeFlag(slot));
        CrossCoreWaitFlag<4, pipe>(C0UbFreeFlag(slot) + AIV_SECOND_FLAG_OFFSET);
    }
}
template <pipe_t pipe>
__aicore__ inline void C0PublishReady()
{
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<4, pipe>(CROSS_CORE_WAIT_FLAG_C0);
        CrossCoreSetFlag<4, pipe>(CROSS_CORE_WAIT_FLAG_C0 + AIV_SECOND_FLAG_OFFSET);
    }
}
// 四个 128 行分片复用已有的 512x128 共享 L1 分配。
// 标志 0..3 与 C0 ready/free 以及旧 C1 整分块标志分离。
constexpr uint32_t C1_L1_SLICE_COUNT = BS_BLOCK_SIZE / MATMUL_WRITE_OFFSET_M;
template <pipe_t pipe>
__aicore__ inline void C1PublishSliceFree(uint32_t slice)
{
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<4, pipe>(slice);
        CrossCoreSetFlag<4, pipe>(slice + AIV_SECOND_FLAG_OFFSET);
    }
}
__aicore__ inline uint32_t C0UbSlotOffset(uint32_t slot)
{
    return 64U * KIBIBYTE + slot * C0UbSlotBytes();
}
constexpr uint32_t VEC_DEAL_VECIDX_DIV = NUMBER_TWO;

constexpr Reg::CastTrait ctHalf2Fp32Zero = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};

struct InitParams {
    GM_ADDR x;
    GM_ADDR phi;
    GM_ADDR alpha;
    GM_ADDR grad_h_in;
    GM_ADDR grad_h_post;
    GM_ADDR grad_h_res;
    GM_ADDR inv_rms;
    GM_ADDR h_mix;
    GM_ADDR h_pre;
    GM_ADDR h_post;
    GM_ADDR gamma;
    GM_ADDR grad_x_post_optional;
    GM_ADDR grad_x;
    GM_ADDR grad_phi;
    GM_ADDR grad_alpha;
    GM_ADDR grad_bias;
    GM_ADDR grad_gamma;
    GM_ADDR workspace;
    TPipe* tPipeIn;
    const MhcPreBackwardTilingData* tilingData;
};

template <class P>
struct V0V1Buffers {
    LocalTensor<P> hPreGradBuf;
    LocalTensor<P> hPreBufS1;
    LocalTensor<P> hPreBufS2;
    LocalTensor<P> hPostBufS1;
    LocalTensor<P> hPostBufS2;
    LocalTensor<P> hResBufS1;
    LocalTensor<P> hFusionBuf;
    LocalTensor<P> gatherFusionOutBuf;
    LocalTensor<P> invRmsBuf;
    LocalTensor<P> calcTmpBuf;
    LocalTensor<uint8_t> brcbTmpBuf;
    uint32_t stepLength;
    uint32_t gatherLength;
};

// Workspace偏移以FP32元素计；N4的hMixGrad后附逐token残差乘积。
// Gamma为成对AIV保存和与补偿；长序列Phi部分和由host追加分配。
struct WorkspaceBuffer {
    uint64_t fusionSize; // 2N + N*N

    uint64_t alphaGradOffset;
    uint64_t biasGradOffset;
    uint64_t invRmsCoeffOffset;
    uint64_t gammaPartialOffset; // 两个 AIV 分开保存 grad_gamma 部分和
    __aicore__ inline void Init(uint64_t bs, uint64_t fs, uint64_t vecCoreNum)
    {
        fusionSize = fs;

        uint64_t alphaGradSize = ALPHA_GRAD_PADDING * vecCoreNum;
        uint64_t biasGradRows = vecCoreNum;

        alphaGradOffset = bs * fusionSize + MhcPreBackward::ResidualProductElements(bs, fusionSize);
        biasGradOffset = alphaGradOffset + alphaGradSize;
        invRmsCoeffOffset = biasGradOffset + biasGradRows * fusionSize;
        gammaPartialOffset = MhcPreBackward::WorkspaceBaseElements(bs, fusionSize, vecCoreNum);
    }

    /**
     * @brief 获取h_mix_grad在指定bs索引位置的偏移
     * @param bsIndex batch*sequence的线性索引 (bsIndex = b * S + s)
     * @return uint64_t 偏移值（以元素为单位）
     */
    __aicore__ inline uint64_t GetHMixGradOffset(uint64_t bsIndex)
    {
        return bsIndex * fusionSize;
    }

    /**
     * @brief 获取指定AIV核心的alpha_grad区域起始偏移
     * @param coreId AIV核心ID索引 [0, vecCoreNum-1]
     * @return uint64_t 偏移值（以元素为单位）
     */
    __aicore__ inline uint64_t GetAlphaGradOffset(uint32_t coreId)
    {
        return alphaGradOffset + coreId * ALPHA_GRAD_PADDING;
    }

    /**
     * @brief 获取bias_grad在指定coreId的偏移
     * @param coreId AIV核心ID索引 [0, vecCoreNum-1]
     * @return uint64_t 偏移值（以元素为单位）
     */
    __aicore__ inline uint64_t GetBiasGradOffset(uint32_t coreId)
    {
        return biasGradOffset + coreId * fusionSize;
    }

    __aicore__ inline uint64_t GetInvRmsCoeffOffset(uint64_t bsIndex)
    {
        return invRmsCoeffOffset + bsIndex;
    }

    __aicore__ inline uint64_t GetPhiPartialBaseOffset(uint32_t nD) const
    {
        return gammaPartialOffset + MhcPreBackward::GAMMA_STATE_PLANES * nD;
    }
    __aicore__ inline uint64_t GetGammaPartialOffset(uint32_t vecIdx, uint64_t nd, uint64_t nD)
    {
        return gammaPartialOffset + vecIdx * nD + nd;
    }

    __aicore__ inline uint64_t GetGammaWaveStateOffset(uint32_t vecIdx, uint64_t nd, uint64_t nD) const
    {
        return gammaPartialOffset + NUMBER_TWO * (vecIdx * nD + nd);
    }
};
} // namespace MhcPreBackwardUtils

#endif // ASCENDC_MHC_PRE_BACKWARD_UTILS_H
