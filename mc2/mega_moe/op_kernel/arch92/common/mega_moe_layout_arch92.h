/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_LAYOUT_ARCH92_H
#define MEGA_MOE_LAYOUT_ARCH92_H

#if __has_include("../../arch35_92/common/mega_moe_gm_layout.h")
#include "../../arch35_92/common/mega_moe_gm_layout.h"
#else
#include "mega_moe_gm_layout.h"
#endif

#ifndef MEGA_MOE_ENABLE_ARCH92_ROW_COMBINE
#define MEGA_MOE_ENABLE_ARCH92_ROW_COMBINE 1
#endif
#ifndef MEGA_MOE_ENABLE_ARCH92_4K_PACKET
#define MEGA_MOE_ENABLE_ARCH92_4K_PACKET 1
#endif

#if (MEGA_MOE_ENABLE_ARCH92_ROW_COMBINE != 0 && MEGA_MOE_ENABLE_ARCH92_ROW_COMBINE != 1) || \
    (MEGA_MOE_ENABLE_ARCH92_4K_PACKET != 0 && MEGA_MOE_ENABLE_ARCH92_4K_PACKET != 1)
#error "Arch92 Combine switches must be 0 or 1"
#endif

namespace MegaMoeImpl {

namespace CommPacketArch92 {
constexpr uint32_t ROW_MODE = MEGA_MOE_ENABLE_ARCH92_ROW_COMBINE ? (MEGA_MOE_ENABLE_ARCH92_4K_PACKET ? 2U : 1U) : 0U;
constexpr uint32_t COMBINE_ROW_ALIGNMENT_BYTES = 4096U;

constexpr uint32_t GetCombineRowAlignmentBytes(bool isMte, bool quantized)
{
    return ROW_MODE != 0U && isMte && !quantized ? COMBINE_ROW_ALIGNMENT_BYTES : 0U;
}
} // namespace CommPacketArch92

namespace LayoutArch92 {

constexpr uint8_t GMM_MODE_HIF4 = 7U;

constexpr int64_t MX_DISPATCH_SCRATCH_BYTES = 2 * 1024;
// 双缓冲每槽至多 32 个 BF16 权重，与量化临时区分隔。
constexpr int64_t HIF4_DISPATCH_TOPK_TEMP_BYTES = 2 * MemoryLayoutDetail::ALIGN_32 * SIZE_BF_16;

constexpr uint32_t HIF4_QGMM_K_L1 = 256U;
constexpr uint32_t HIF4_QGMM_SCALE_K_L1 = 512U;
constexpr uint32_t HIF4_QGMM_L1_BANK_COUNT = 2U;

enum class Hif4Mode : uint8_t {
    DISABLED,
    HIF4_TO_HIF4,
    HIF4_TO_MXFP8,
    MXFP8_TO_MXFP8,
};

HOST_DEVICE constexpr void SetExpertTensorStorage(uint8_t gmmMode, Hif4Mode hif4Mode, TensorStorageSpec& inputStorage,
                                                  TensorStorageSpec& activationStorage)
{
    auto inputFormat = StorageFormat::MXFP8;
    if (hif4Mode == Hif4Mode::HIF4_TO_HIF4 || hif4Mode == Hif4Mode::HIF4_TO_MXFP8) {
        inputFormat = StorageFormat::HIF4;
    } else if (hif4Mode == Hif4Mode::DISABLED && IsA4W4GmmMode(gmmMode)) {
        inputFormat = StorageFormat::MXFP4;
    }
    inputStorage = {inputFormat};
    activationStorage = {hif4Mode == Hif4Mode::HIF4_TO_HIF4 ? StorageFormat::HIF4 : StorageFormat::MXFP8};
}

HOST_DEVICE constexpr void SetTensorStorage(CclComputeLayoutParams& params, uint8_t moeGmmMode, uint8_t sharedGmmMode,
                                            Hif4Mode moeHif4Mode = Hif4Mode::DISABLED,
                                            Hif4Mode sharedHif4Mode = Hif4Mode::DISABLED)
{
    SetExpertTensorStorage(moeGmmMode, moeHif4Mode, params.dispatchInputStorage, params.activationOutputStorage);
    SetExpertTensorStorage(sharedGmmMode, sharedHif4Mode, params.sharedInputStorage, params.sharedActivationStorage);
}

HOST_DEVICE constexpr bool NeedsExpertGmm2Ready(const CclComputeLayoutParams& params, bool alignCombineRows)
{
    return NeedsMteExpertGmm2Ready(params) || alignCombineRows;
}

HOST_DEVICE constexpr CclCommLayoutParams MakeCclCommLayoutParams(const CclComputeLayoutParams& compute)
{
    CclCommLayoutParams comm{};
    comm.numMaxTokensPerRank = compute.numMaxTokensPerRank;
    comm.topK = compute.topK;
    comm.h = compute.h;
    comm.moeExpertPerRank = compute.moeExpertPerRank;
    comm.epWorldSize = compute.epWorldSize;
    comm.yDtypeSize = SIZE_BF_16;
    comm.elemsPerByte = compute.dispatchInputStorage.IsPacked4Bit() ? 2U : 1U;
    comm.dispatchStorage = compute.dispatchInputStorage;
    comm.serverCombineReduce = IsServerCombineDedupOn(compute.dedupMode);
    comm.topkWeightsPrefetch =
        compute.topkWeightsPrefetch || IsCombineDedupOn(compute.dedupMode) || comm.serverCombineReduce;
    comm.isQuantCombine = compute.combineQuant;
    comm.topoType = compute.topoType;
    comm.combineRowAlignmentBytes =
        CommPacketArch92::GetCombineRowAlignmentBytes(comm.topoType == TOPO_TYPE_MTE, comm.isQuantCombine);
    comm.serverNum = compute.serverNum;
    return comm;
}

HOST_DEVICE constexpr CclStageRingConfig GetStageRingConfig(const CclComputeLayoutParams& params)
{
    return params.topoType == TOPO_TYPE_MTE ? CclStageRingConfig{} : CalcCclStageRingConfig(params);
}

HOST_DEVICE constexpr void SetWorkspaceParams(CclComputeLayoutParams& params, uint8_t moeGmmMode, uint8_t sharedGmmMode,
                                              Hif4Mode moeHif4Mode, Hif4Mode sharedHif4Mode)
{
    params.ring = GetStageRingConfig(params);
    params.reserveGmm1Output = true;
    params.reserveCumsum = false;
    // 已完成 tiling 的 HiF4 专家直接使用下发的存储格式；容量预估仍可显式传入模式。
    if (moeGmmMode != GMM_MODE_HIF4 || moeHif4Mode != Hif4Mode::DISABLED) {
        SetExpertTensorStorage(moeGmmMode, moeHif4Mode, params.dispatchInputStorage, params.activationOutputStorage);
    }
    if (sharedGmmMode != GMM_MODE_HIF4 || sharedHif4Mode != Hif4Mode::DISABLED) {
        SetExpertTensorStorage(sharedGmmMode, sharedHif4Mode, params.sharedInputStorage,
                               params.sharedActivationStorage);
    }
}

HOST_DEVICE constexpr WorkspaceLayout MakeWorkspaceLayout(CclComputeLayoutParams params, uint8_t moeGmmMode,
                                                          uint8_t sharedGmmMode, bool alignCombineRows = false,
                                                          Hif4Mode moeHif4Mode = Hif4Mode::DISABLED,
                                                          Hif4Mode sharedHif4Mode = Hif4Mode::DISABLED)
{
    SetWorkspaceParams(params, moeGmmMode, sharedGmmMode, moeHif4Mode, sharedHif4Mode);
    return WorkspaceLayout(params, NeedsExpertGmm2Ready(params, alignCombineRows));
}

// 根据已解析的专家格式计算 MTE 所需容量，不是仅按形状估算的 SymmBuffer 上界。
struct MteWindowLayout {
    CclCommLayoutParams comm;
    WorkspaceLayout workspace;

    HOST_DEVICE constexpr int64_t RequiredBytes() const
    {
        return CalcCclComputeOffset(comm) + workspace.workspaceSize;
    }
};

HOST_DEVICE constexpr MteWindowLayout MakeMteWindowLayout(CclComputeLayoutParams params, uint8_t moeGmmMode,
                                                          uint8_t sharedGmmMode, Hif4Mode moeHif4Mode,
                                                          Hif4Mode sharedHif4Mode)
{
    params.topoType = TOPO_TYPE_MTE;
    SetWorkspaceParams(params, moeGmmMode, sharedGmmMode, moeHif4Mode, sharedHif4Mode);
    const auto comm = MakeCclCommLayoutParams(params);
    const auto workspace = WorkspaceLayout(params, NeedsExpertGmm2Ready(params, comm.combineRowAlignmentBytes != 0U));
    return {comm, workspace};
}

// Dispatch 已确定为 HiF4。每 64 个元素含 scale 在内，MXFP8 占 66 字节，HiF4 占 36 字节。
// 两侧激活和独立的共享输入按 MXFP8 上界建窗。预量化时由调用方指定复用输入。
HOST_DEVICE constexpr int64_t CalcHif4MteWindowBudget(CclComputeLayoutParams params)
{
    // TopK 为 1 时不会启用 Dispatch 去重；其余场景预留去重表，保留原有 Combine 位。
    if (params.topK > 1) {
        params.dedupMode |= DEDUP_MODE_DISPATCH_ONLY;
    }
    const auto window =
        MakeMteWindowLayout(params, GMM_MODE_HIF4, GMM_MODE_A8W8_ND, Hif4Mode::HIF4_TO_MXFP8, Hif4Mode::DISABLED);
    return MemoryLayoutDetail::CeilAlign(window.RequiredBytes(), MemoryLayoutDetail::ALIGN_512);
}

struct Hif4QuantUbLayout {
    int64_t sourceBytes;
    int64_t e8Bytes;
    int64_t e1p8Bytes;
    int64_t e1p16Bytes;

    HOST_DEVICE constexpr int64_t ScratchBytes() const
    {
        return e8Bytes + e1p8Bytes + e1p16Bytes;
    }
};

HOST_DEVICE constexpr Hif4QuantUbLayout CalcHif4QuantUbLayout(int64_t elements)
{
    constexpr int64_t groupElements = TensorStorageSpec::HIF4_SCALE_GROUP_ELEMENTS;
    // 对齐到 Hif4ElementQuant 和 Hif4ScalesOut 的向量读取步长。
    constexpr int64_t groupCountPerElementPass = 16;
    constexpr int64_t groupCountPerScalePass = 256;
    const int64_t sourceElements = MemoryLayoutDetail::CeilAlign(elements, groupCountPerElementPass * groupElements);
    const int64_t scratchGroups =
        MemoryLayoutDetail::CeilAlign(MemoryLayoutDetail::CeilDiv(elements, groupElements), groupCountPerScalePass);
    return {sourceElements * SIZE_BF_16, scratchGroups * SIZE_BF_16, scratchGroups, scratchGroups * SIZE_BF_16};
}

HOST_DEVICE constexpr int64_t CalcHif4DispatchScratchBytes(const Hif4QuantUbLayout& hif4, bool hasMx)
{
    return hasMx && hif4.ScratchBytes() < MX_DISPATCH_SCRATCH_BYTES ? MX_DISPATCH_SCRATCH_BYTES : hif4.ScratchBytes();
}

// 仅计算 Dispatch/SendMask 的动态量化区，路由表、标记和预量化拷贝槽另算。
HOST_DEVICE constexpr int64_t CalcMteDispatchQuantUbBytes(const CclComputeLayoutParams& params,
                                                          bool bf16TopkWeights = false)
{
    const bool separateShared = params.sharedExpertNum > 0 && params.sharedInputIndependent;
    const bool routedHif4 = params.dispatchInputStorage.format == StorageFormat::HIF4;
    const bool sharedHif4 = separateShared && params.sharedInputStorage.format == StorageFormat::HIF4;
    const bool hasHif4 = routedHif4 || sharedHif4;
    const bool hasMx = !routedHif4 || (separateShared && !sharedHif4);
    const bool carryWeights = params.topkWeightsPrefetch || IsCombineDedupOn(params.dedupMode);
    const auto routed = CalcTokenScaleLayout(params.h, params.dispatchInputStorage, params.topK, carryWeights);
    const auto shared = CalcTokenScaleLayout(params.h, params.sharedInputStorage, 0, false);
    const auto hif4 = CalcHif4QuantUbLayout(params.h);
    const int64_t inputBytes = hasHif4 ? hif4.sourceBytes : MemoryLayoutDetail::CeilAlign(params.h, 128) * SIZE_BF_16;
    const int64_t scratchBytes = hasHif4 ? CalcHif4DispatchScratchBytes(hif4, hasMx) : MX_DISPATCH_SCRATCH_BYTES;
    const int64_t weightTempBytes = hasHif4 && carryWeights && bf16TopkWeights ? HIF4_DISPATCH_TOPK_TEMP_BYTES : 0;
    // 路由专家与共享专家复用输入和临时区，各自保留输出双缓冲。
    return 2 * (inputBytes + routed.tokenScaleBytes + (separateShared ? shared.tokenScaleBytes : 0)) + scratchBytes +
           weightTempBytes;
}

// 普通 QGMM 的两个 L1 bank 各放一份 A、B、ScaleA、ScaleB；HiF4 路径不使用 bias。
HOST_DEVICE constexpr int64_t CalcHif4GmmL1Bytes(TensorStorageSpec a, uint32_t tileM, uint32_t tileN)
{
    constexpr TensorStorageSpec b{StorageFormat::HIF4};
    const int64_t aBytes = tileM * (CalcStorageDataBytes(HIF4_QGMM_K_L1, a) + a.ScaleRowBytes(HIF4_QGMM_SCALE_K_L1));
    const int64_t bBytes = tileN * (CalcStorageDataBytes(HIF4_QGMM_K_L1, b) + b.ScaleRowBytes(HIF4_QGMM_SCALE_K_L1));
    return HIF4_QGMM_L1_BANK_COUNT * (aBytes + bBytes);
}

} // namespace LayoutArch92
} // namespace MegaMoeImpl

#endif // MEGA_MOE_LAYOUT_ARCH92_H
