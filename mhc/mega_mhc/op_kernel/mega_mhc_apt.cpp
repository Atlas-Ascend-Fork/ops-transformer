/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310

#include "kernel_tiling/kernel_tiling.h"
#include "arch35/mega_mhc_common.h"
#include "arch35/mega_mhc_tiling_key.h"
#include "arch35/streaming/streaming_pipeline.h"
#include "arch35/schedule_mk.h"
#include "arch35/schedule_bs.h"
#include "arch35/schedule_3bf16_gen.h"
#include "arch35/schedule_3bf16_fused256.h"
#include "arch35/schedule_3bf16_resident_mid.h"
#include "arch35/schedule_m16_split_k.h"
#include "arch35/m16_split_k/paired/schedule.h"
#include "arch35/producer_resident_external_mix/mega_mhc_resident_schedule_mk.h"
#include "arch35/producer_resident_external_mix/mega_mhc_resident_schedule_bs.h"

using namespace AscendC;
using namespace MegaMhc;

/** Dispatch Ascend 950 inference schedules while preserving streaming, resident external-mix,
 * and generic MK/BS executors.
 */
template <uint16_t TILING_MODE, bool WITH_MID, bool USE_HF32, bool SKIP_RMS0, bool FULL_M_BLOCKS>
__global__ __aicore__ void mega_mhc(GM_ADDR x, GM_ADDR residual, GM_ADDR postMix, GM_ADDR fn, GM_ADDR mixScales,
                                    GM_ADDR mixBases, GM_ADDR rmsNorm1Weight, GM_ADDR combResMix,
                                    GM_ADDR shiftedPrevMix, GM_ADDR rmsNorm0Weight, GM_ADDR rmsNormMidWeight,
                                    GM_ADDR newResidual, GM_ADDR newPostMix, GM_ADDR newCombResMix, GM_ADDR newPrevMix,
                                    GM_ADDR y, GM_ADDR yQuant, GM_ADDR yScale, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using T = DTYPE_X;
    using FnT = DTYPE_FN;

    if constexpr (TILING_MODE == MEGA_MHC_M16_SPLIT_K_PAIRED || TILING_MODE == MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL) {
        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<Compute::RmsWeightType, float>::value &&
                      (IsSameType<FnT, bfloat16_t>::value || IsSameType<FnT, float>::value)) {
            Schedule::M16SplitKPaired::Run<FnT, TILING_MODE == MEGA_MHC_M16_SPLIT_K_PAIRED_TAIL, SKIP_RMS0,
                                           FULL_M_BLOCKS, WITH_MID, USE_HF32>(
                x, residual, postMix, fn, mixScales, mixBases, rmsNorm1Weight, combResMix, rmsNorm0Weight,
                rmsNormMidWeight, newResidual, newPostMix, newCombResMix, y, yQuant, yScale, workspaceGM, tilingGM);
        }
        return;
    }
    if constexpr (TILING_MODE == MEGA_MHC_M16_SPLIT_K || TILING_MODE == MEGA_MHC_M16_SPLIT_K_COMPACT) {
        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<Compute::RmsWeightType, float>::value &&
                      (TILING_MODE != MEGA_MHC_M16_SPLIT_K_COMPACT || USE_HF32 || IsSameType<FnT, bfloat16_t>::value)) {
            Schedule::M16SplitK::Run<FnT, USE_HF32, TILING_MODE == MEGA_MHC_M16_SPLIT_K_COMPACT, WITH_MID, SKIP_RMS0,
                                     FULL_M_BLOCKS>(
                x, residual, postMix, fn, mixScales, mixBases, rmsNorm1Weight, combResMix, rmsNorm0Weight,
                rmsNormMidWeight, newResidual, newPostMix, newCombResMix, y, yQuant, yScale, workspaceGM, tilingGM);
        }
        return;
    }

    GET_TILING_DATA(tilingData, tilingGM);
    __gm__ uint8_t* userWorkspace = GetUserWorkspace(workspaceGM);

    if constexpr (TILING_MODE == MEGA_MHC_HF32_FUSED256 || TILING_MODE == MEGA_MHC_HF32_RESIDENT_MID) {
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            constexpr bool kPhiPrePacked = IsSameType<FnT, bfloat16_t>::value;
            Schedule::Fused256::PhiSource phi{fn};
            if constexpr (TILING_MODE == MEGA_MHC_HF32_RESIDENT_MID) {
                if constexpr (WITH_MID) {
                    Schedule::Fused256::RunResidentMidSchedule<kPhiPrePacked, USE_HF32>(
                        x, residual, postMix, phi, mixScales, mixBases, rmsNorm1Weight, combResMix, shiftedPrevMix,
                        rmsNorm0Weight, rmsNormMidWeight, newResidual, newPostMix, newCombResMix, newPrevMix, y,
                        userWorkspace, tilingData, yQuant, yScale);
                }
            } else {
                Schedule::Fused256::RunFused256Schedule<WITH_MID, kPhiPrePacked, USE_HF32>(
                    x, residual, postMix, phi, mixScales, mixBases, rmsNorm1Weight, combResMix, shiftedPrevMix,
                    rmsNorm0Weight, rmsNormMidWeight, newResidual, newPostMix, newCombResMix, newPrevMix, y,
                    userWorkspace, tilingData, yQuant, yScale);
            }
        }
        return;
    }

    Kernel::Tensors<T> tensors;
    tensors.hOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    tensors.residual.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual));
    tensors.hPost.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(postMix));
    tensors.hRes.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(combResMix));
    if constexpr (IsSameType<FnT, bfloat16_t>::value) {
        tensors.packedPhiIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fn));
    } else {
        tensors.phi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fn));
    }
    tensors.alpha.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mixScales));
    tensors.bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mixBases));
    tensors.gamma1.SetGlobalBuffer(reinterpret_cast<__gm__ Compute::RmsWeightType*>(rmsNorm1Weight));
    tensors.hasShiftedPrevMix = shiftedPrevMix != nullptr;
    if (tensors.hasShiftedPrevMix) {
        tensors.shiftedPrevMix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shiftedPrevMix));
        tensors.hPreNew.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newPrevMix));
    }
    if constexpr (!SKIP_RMS0) {
        tensors.gamma0.SetGlobalBuffer(reinterpret_cast<__gm__ Compute::RmsWeightType*>(rmsNorm0Weight));
    }
    tensors.hInPrime.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    if (Kernel::HasMxFp8Output(tilingData.outputMode)) {
        tensors.yQuant.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(yQuant));
        tensors.yScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(yScale));
        if (tilingData.rowTileMode != 0U) {
            tensors.rms1Input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(userWorkspace + tilingData.rms1InputOffset));
        }
    }
    tensors.hPostNew.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newPostMix));
    tensors.hResNew.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newCombResMix));
    tensors.x2Out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(newResidual));
    tensors.partialMm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace + tilingData.partialMmOffset));
    tensors.partialRms.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace + tilingData.partialRmsOffset));
    tensors.partialRms1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace + tilingData.partialRms1Offset));
    tensors.stage.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace + tilingData.stageOffset));
    if constexpr (WITH_MID) {
        tensors.gamma2.SetGlobalBuffer(reinterpret_cast<__gm__ Compute::RmsWeightType*>(rmsNormMidWeight));
    }

    if constexpr (TILING_MODE == MEGA_MHC_3BF16_GEN) {
        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<Compute::RmsWeightType, float>::value) {
            tensors.packedPhi.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(userWorkspace + tilingData.packedPhiOffset));
            Schedule::RunGeneral3Bf16Schedule<WITH_MID, !SKIP_RMS0>(tensors, tilingData);
        }
        return;
    }

    if constexpr (IsSameType<T, bfloat16_t>::value && !WITH_MID && SKIP_RMS0 &&
                  (TILING_MODE == MEGA_MHC_STREAMING || TILING_MODE == MEGA_MHC_STREAMING_SMALL)) {
        constexpr uint32_t blockM =
            TILING_MODE == MEGA_MHC_STREAMING_SMALL ? Streaming::kSmallBlockRows : Streaming::kLargeBlockRows;
        Streaming::Run<T, false, false, FULL_M_BLOCKS, blockM>(tensors, tilingData, userWorkspace);
        return;
    }
    if constexpr (IsSameType<T, bfloat16_t>::value && !WITH_MID && SKIP_RMS0 && TILING_MODE == MEGA_MHC_SPLIT_M_K) {
        if (tensors.hasShiftedPrevMix) {
            if (tilingData.mainBlockM == Streaming::kSmallBlockRows) {
                Streaming::Run<T, false, false, FULL_M_BLOCKS, Streaming::kSmallBlockRows>(tensors, tilingData,
                                                                                           userWorkspace);
            } else {
                Streaming::Run<T, false, false, FULL_M_BLOCKS, Streaming::kLargeBlockRows>(tensors, tilingData,
                                                                                           userWorkspace);
            }
            return;
        }
    }
    if constexpr (!WITH_MID && SKIP_RMS0) {
        if (tensors.hasShiftedPrevMix) {
            if constexpr (TILING_MODE == MEGA_MHC_SPLIT_M_K) {
                Schedule::ProducerResidentExternalMix::RunMkSchedule<T, false, USE_HF32, false>(tensors, tilingData);
            } else if constexpr (TILING_MODE == MEGA_MHC_SPLIT_BS) {
                Schedule::ProducerResidentExternalMix::RunBsSchedule<T, false, USE_HF32, false>(tensors, tilingData);
            }
            return;
        }
    }

    if constexpr (TILING_MODE == MEGA_MHC_LEAN_WAVE || TILING_MODE == MEGA_MHC_LEAN_MK) {
        if constexpr (FULL_M_BLOCKS) {
            constexpr bool shortWave = TILING_MODE == MEGA_MHC_LEAN_WAVE;
            Schedule::RunMkWaveSchedule<T, false, true, true, shortWave>(tensors, tilingData);
        } else {
            Schedule::RunMkSingleInplaceWaveSchedule<T, true>(tensors, tilingData);
        }
    } else if constexpr (TILING_MODE == MEGA_MHC_FP32_WAVE) {
        if constexpr (WITH_MID) {
            if constexpr (IsSameType<T, bfloat16_t>::value) {
                Schedule::RunMidWave<T>(tensors, tilingData);
            }
        } else if constexpr (FULL_M_BLOCKS) {
            Schedule::RunMkWaveSchedule<T, false, !SKIP_RMS0, true, true>(tensors, tilingData);
        } else if (tilingData.outputMode != Kernel::kOutputModeUnquantized && tilingData.waveEpilogueInplace == 0U) {
            Schedule::RunMkWaveSchedule<T, false, !SKIP_RMS0, false, true>(tensors, tilingData);
        } else {
            Schedule::RunMkSingleInplaceWaveSchedule<T, !SKIP_RMS0>(tensors, tilingData);
        }
    } else if constexpr (TILING_MODE == MEGA_MHC_SPLIT_M_K) {
        Schedule::RunMkSchedule<T, WITH_MID, USE_HF32, !SKIP_RMS0, FULL_M_BLOCKS>(tensors, tilingData);
    } else if constexpr (TILING_MODE == MEGA_MHC_SPLIT_BS) {
        Schedule::RunBsSchedule<T, WITH_MID, USE_HF32, !SKIP_RMS0>(tensors, tilingData);
    }
}

#endif // defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
