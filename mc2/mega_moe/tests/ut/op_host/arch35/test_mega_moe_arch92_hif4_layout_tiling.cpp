/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include "../../../../op_kernel/arch92/common/mega_moe_layout_arch92.h"

namespace MegaMoeUT {
using namespace MegaMoeImpl;
using LayoutArch92::GMM_MODE_HIF4;
using LayoutArch92::Hif4Mode;

constexpr bool CheckIndependentHif4ActivationLayouts()
{
    CclComputeLayoutParams params{};
    params.sharedExpertNum = 1;
    LayoutArch92::SetTensorStorage(params, GMM_MODE_HIF4, GMM_MODE_HIF4, Hif4Mode::HIF4_TO_MXFP8,
                                   Hif4Mode::HIF4_TO_HIF4);
    return !params.sharedInputIndependent && params.dispatchInputStorage.ScaleRowBytes(7168) == 448 &&
           params.sharedInputStorage.ScaleRowBytes(7168) == 448 &&
           params.activationOutputStorage.ScaleRowBytes(2048) == 64 &&
           params.sharedActivationStorage.ScaleRowBytes(2048) == 128 &&
           CalcStorageDataBytes(2048, params.activationOutputStorage) == 2048 &&
           CalcStorageDataBytes(2048, params.sharedActivationStorage) == 1024;
}

constexpr bool CheckSharedOnlyHif4()
{
    CclComputeLayoutParams params{};
    params.sharedExpertNum = 1;
    params.sharedInputIndependent = true;
    LayoutArch92::SetTensorStorage(params, GMM_MODE_A8W8_ND, GMM_MODE_HIF4, Hif4Mode::DISABLED, Hif4Mode::HIF4_TO_HIF4);
    return params.sharedInputIndependent && !params.dispatchInputStorage.IsPacked4Bit() &&
           params.sharedInputStorage.format == StorageFormat::HIF4 &&
           params.dispatchInputStorage.ScaleRowBytes(7168) == 224 &&
           params.activationOutputStorage.ScaleRowBytes(2048) == 64 &&
           params.sharedActivationStorage.ScaleRowBytes(2048) == 128;
}

constexpr bool CheckLegacyAndMxfp8Hif4InputFormats()
{
    CclComputeLayoutParams params{};
    LayoutArch92::SetTensorStorage(params, GMM_MODE_A4W4_NZ, GMM_MODE_A8W4_NZ);
    if (params.dispatchInputStorage.format != StorageFormat::MXFP4 ||
        params.activationOutputStorage.format != StorageFormat::MXFP8 ||
        params.sharedInputStorage.format != StorageFormat::MXFP8) {
        return false;
    }
    LayoutArch92::SetTensorStorage(params, GMM_MODE_HIF4, GMM_MODE_HIF4, Hif4Mode::MXFP8_TO_MXFP8,
                                   Hif4Mode::HIF4_TO_HIF4);
    return params.dispatchInputStorage.format == StorageFormat::MXFP8 &&
           params.activationOutputStorage.format == StorageFormat::MXFP8 &&
           params.sharedActivationStorage.format == StorageFormat::HIF4;
}

constexpr TensorStorageSpec HIF4{StorageFormat::HIF4};
constexpr TensorStorageSpec MXFP4{StorageFormat::MXFP4};
constexpr auto HIF4_RECORD = CalcTokenScaleLayout(7168, HIF4, 6, true);

constexpr CclComputeLayoutParams MteParams()
{
    CclComputeLayoutParams params{};
    params.h = 7168;
    params.hiddenDim = 4096;
    params.bs = 17;
    params.numMaxTokensPerRank = 17;
    params.maxOutputSize = 65;
    params.moeExpertPerRank = 8;
    params.epWorldSize = 2;
    params.topK = 6;
    params.aicNum = 64;
    params.sharedExpertNum = 2;
    params.combineSyncSlotCountPerExpert = 64;
    params.topkWeightsPrefetch = true;
    return params;
}

constexpr bool CheckMteWindowBytes()
{
    constexpr auto sharedMxfp8 = LayoutArch92::MakeMteWindowLayout(MteParams(), GMM_MODE_HIF4, GMM_MODE_HIF4,
                                                                   Hif4Mode::HIF4_TO_HIF4, Hif4Mode::HIF4_TO_MXFP8);
    constexpr auto sharedHif4 = LayoutArch92::MakeMteWindowLayout(MteParams(), GMM_MODE_HIF4, GMM_MODE_HIF4,
                                                                  Hif4Mode::HIF4_TO_HIF4, Hif4Mode::HIF4_TO_HIF4);
    constexpr auto ccl = CalcCclCommLayout(sharedMxfp8.comm);
    auto mxParams = MteParams();
    mxParams.dispatchFp4 = true;
    const auto mx = LayoutArch92::MakeWorkspaceLayout(mxParams, GMM_MODE_A4W4_NZ, GMM_MODE_A8W4_NZ, true);
    return mx.mte.sync.gmm2ReadyTileCountByMGroup.sizeBytes == CalcMGroupReadyCounterBytes(mxParams) &&
           sharedHif4.workspace.mte.sync.gmm2ReadyTileCountByMGroup.sizeBytes == 0 &&
           ccl.quantTokenScale.sizeBytes == 69120 && sharedMxfp8.workspace.routed.gmm1Input.scale.sizeBytes == 29184 &&
           sharedMxfp8.workspace.routed.gmm2Input.scale.sizeBytes == 8704 &&
           sharedHif4.workspace.routed.gmm2Input.scale.sizeBytes == 8704 &&
           sharedMxfp8.workspace.shared.gmm1Input.data.sizeBytes == 0 &&
           sharedMxfp8.workspace.shared.gmm2Input.scale.sizeBytes == 2560 &&
           sharedHif4.workspace.shared.gmm2Input.scale.sizeBytes == 4608 &&
           sharedMxfp8.RequiredBytes() == CalcCclComputeOffset(sharedMxfp8.comm) + sharedMxfp8.workspace.workspaceSize;
}

constexpr bool CheckMteIndependentSharedInputBytes()
{
    auto params = MteParams();
    params.sharedInputIndependent = true;
    const auto plan = LayoutArch92::MakeMteWindowLayout(params, GMM_MODE_HIF4, GMM_MODE_HIF4, Hif4Mode::MXFP8_TO_MXFP8,
                                                        Hif4Mode::HIF4_TO_HIF4);
    return plan.comm.dispatchStorage.format == StorageFormat::MXFP8 &&
           plan.workspace.shared.gmm1Input.data.sizeBytes == 68608 &&
           plan.workspace.shared.gmm2Input.scale.sizeBytes == 4608;
}

constexpr bool CheckDispatchQuantUbBytes()
{
    auto params = MteParams();
    LayoutArch92::SetTensorStorage(params, GMM_MODE_HIF4, GMM_MODE_HIF4, Hif4Mode::HIF4_TO_HIF4,
                                   Hif4Mode::HIF4_TO_MXFP8);
    if (LayoutArch92::CalcMteDispatchQuantUbBytes(params) != 38080 ||
        LayoutArch92::CalcMteDispatchQuantUbBytes(params, true) != 38208) {
        return false;
    }
    params.sharedInputIndependent = true;
    LayoutArch92::SetTensorStorage(params, GMM_MODE_HIF4, GMM_MODE_A8W8_NZ, Hif4Mode::HIF4_TO_HIF4);
    return LayoutArch92::CalcMteDispatchQuantUbBytes(params) == 53632 &&
           LayoutArch92::CalcMteDispatchQuantUbBytes(params, true) == 53760;
}

static_assert(CheckMteWindowBytes(), "shared Activation controls only its own GMM2 input layout");
static_assert(CheckMteIndependentSharedInputBytes(), "routed MXFP8 and shared HiF4 do not share the GMM1 input");
constexpr bool CheckCclWindowUpperBound(uint32_t divisor)
{
    auto actual = MteParams();
    actual.activationOutputDivisor = divisor;
    actual.dedupMode = 3;
    actual.sharedInputIndependent = true;
    LayoutArch92::SetTensorStorage(actual, GMM_MODE_HIF4, GMM_MODE_HIF4, Hif4Mode::HIF4_TO_HIF4,
                                   Hif4Mode::MXFP8_TO_MXFP8);
    const auto comm = LayoutArch92::MakeCclCommLayoutParams(actual);
    const auto workspace =
        LayoutArch92::MakeWorkspaceLayout(actual, GMM_MODE_HIF4, GMM_MODE_HIF4, comm.combineRowAlignmentBytes != 0U);
    // 建窗时传入激活输出宽度；Kernel 仅从已下发的存储格式重建 Workspace。
    auto budgetParams = MteParams();
    budgetParams.hiddenDim = 2 * (actual.hiddenDim / divisor);
    budgetParams.dedupMode = 1;
    budgetParams.sharedInputIndependent = true;
    const auto budget = LayoutArch92::CalcHif4MteWindowBudget(budgetParams);
    // 预量化复用输入，恰好省去一份按 MXFP8 上界预留的共享输入区。
    budgetParams.sharedInputIndependent = false;
    const auto reused = LayoutArch92::CalcHif4MteWindowBudget(budgetParams);
    const auto rowBytes = CalcTokenScaleLayout(budgetParams.h, {StorageFormat::MXFP8}, 0, false).tokenScaleBytes;
    return workspace.routed.gmm2Input.data.sizeBytes == actual.maxOutputSize * (actual.hiddenDim / divisor) / 2 &&
           budget - reused ==
               MemoryLayoutDetail::CeilAlign(budgetParams.bs * rowBytes, MemoryLayoutDetail::ALIGN_512) &&
           budget >= CalcCclComputeOffset(comm) + workspace.workspaceSize &&
           budget % MemoryLayoutDetail::ALIGN_512 == 0;
}
static_assert(CheckCclWindowUpperBound(2), "门控激活的建窗预算必须覆盖实际布局");
static_assert(CheckCclWindowUpperBound(1), "GELU 的建窗预算必须覆盖完整激活宽度");
static_assert(CheckDispatchQuantUbBytes(), "Dispatch quantization shares scratch but not output slots");
static_assert(LayoutArch92::CalcHif4QuantUbLayout(5056).sourceBytes == 10240, "round the source to a vector pass");
static_assert(LayoutArch92::CalcHif4QuantUbLayout(16385).ScratchBytes() == 2560, "round scratch to a scale pass");
static_assert(LayoutArch92::CalcHif4GmmL1Bytes(HIF4, 256, 256) == 163840, "A4W4 needs two banks");
static_assert(LayoutArch92::CalcHif4GmmL1Bytes({StorageFormat::MXFP8}, 256, 256) == 221184,
              "A8W4 needs two banks with wider A data and narrower A scales");

static_assert(HIF4.format != MXFP4.format && HIF4.ElementBits() == MXFP4.ElementBits(),
              "HiF4 and MXFP4 share the data width, not the scale format");
static_assert(HIF4.IsPacked4Bit() && MXFP4.IsPacked4Bit(), "both formats pack two elements per byte");
static_assert(CheckIndependentHif4ActivationLayouts(), "route and shared activation formats must be independent");
static_assert(CheckSharedOnlyHif4(), "shared HiF4 must preserve the routed legacy layout");
static_assert(CheckLegacyAndMxfp8Hif4InputFormats(), "each expert mode selects its final input and activation formats");
static_assert(HIF4.ScaleRowBytes(65) == 8, "each partial HiF4 K64 group owns a scale");
static_assert(HIF4_RECORD.dataBytes == 3584 && HIF4_RECORD.weightOffsetBytes == 4032 &&
                  HIF4_RECORD.tokenScaleBytes == 4064,
              "topK weights follow the aligned HiF4 scale segment");
static_assert(sizeof(TensorStorageSpec) == sizeof(uint32_t), "storage descriptor width must not change");
static_assert(sizeof(CclComputeLayoutParams) == 168 && offsetof(CclComputeLayoutParams, reserveGmm1Output) == 143 &&
                  offsetof(CclComputeLayoutParams, sharedInputIndependent) == 145 &&
                  offsetof(CclComputeLayoutParams, dispatchInputStorage) == 152 &&
                  offsetof(CclComputeLayoutParams, sharedActivationStorage) == 164,
              "preserve the legacy A5/A6 compute tiling layout");
} // namespace MegaMoeUT
