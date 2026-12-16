/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla.cpp
 * \brief MixedQuantFlashMla A16C4 device entry
 */

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "util.h"
#include "../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../common/op_kernel/vector_common.h"

#include "arch35/mixed_quant_flash_mla_common_def.h"
#include "arch35/mixed_quant_flash_mla_tiling_data.h"
#include "arch35/mixed_quant_flash_mla_block_cube.h"
#include "arch35/mixed_quant_flash_mla_block_vec.h"
#include "arch35/mixed_quant_flash_mla_block_vec_flashdecode.h"
#include "arch35/mixed_quant_flash_mla_block_vec_a16c4_input_pingpong_m64.h"
#include "arch35/mixed_quant_flash_mla_kernel_a16c4_input_pingpong.h"
#if (__NPU_ARCH__ == 3510)
#include "arch35/mixed_quant_flash_mla_kernel_a16c4_split_m32.h"
#endif
using namespace AscendC;
using namespace optiling;

template <bool SplitM, bool FiaM12 = false>
inline __aicore__ void mixed_quant_flash_mla_a16c4(GM_ADDR query, GM_ADDR key, GM_ADDR kDescale, GM_ADDR blockTable,
                                                   GM_ADDR cacheSeqLens, GM_ADDR cuSeqLensQ, GM_ADDR sequsedQ,
                                                   GM_ADDR metadata, GM_ADDR kRope, GM_ADDR attnOut, GM_ADDR softmaxLse,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // TPipe's constructor already calls InitSocState(); construct it first and
    // drop the duplicate explicit call (was run twice before the first memory op).
    TPipe pipe;
    fa_base_matmul::ResetIdCounter();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && defined(__DAV_C310_CUBE__)
    using CB = BaseApi::MixedQuantFlashMlaBlockCubeA16C4M64<true, SplitM, FiaM12>;
#else
    using CB = BaseApi::MixedQuantFlashMlaBlockCubeA16C4M64<false, false>;
#endif
    using VB = BaseApi::MixedQuantFlashMlaBlockVecA16C4InputPingpongM64<FiaM12>;
    using CD = BaseApi::MixedQuantFlashMlaBlockCubeFp8Dummy<
        bfloat16_t, float, LayOutTypeEnum::LAYOUT_TND, static_cast<S1TemplateType>(A16C4_M64_PROFILE_M),
        S2TemplateType::Aligned128, DTemplateType::Aligned576, DTemplateType::Aligned512, KvLayoutType_PA_BNBD>;
    using VD = BaseApi::MixedQuantFlashMlaBlockVecFp8Dummy<
        bfloat16_t, float, bfloat16_t, LayOutTypeEnum::LAYOUT_TND, LayOutTypeEnum::LAYOUT_TND,
        static_cast<S1TemplateType>(A16C4_M64_PROFILE_M), S2TemplateType::Aligned128, DTemplateType::Aligned576,
        DTemplateType::Aligned512, false, KvLayoutType_PA_BNBD, true>;
    using FD = BaseApi::MixedQuantFlashMlaBlockVecFlashDecodeFp8<
        bfloat16_t, float, bfloat16_t, LayOutTypeEnum::LAYOUT_TND, LayOutTypeEnum::LAYOUT_TND,
        static_cast<S1TemplateType>(A16C4_M64_PROFILE_M), S2TemplateType::Aligned128, DTemplateType::Aligned576,
        DTemplateType::Aligned512>;
    using FDD = BaseApi::MixedQuantFlashMlaBlockVecFlashDecodeFp8Dummy<
        bfloat16_t, float, bfloat16_t, LayOutTypeEnum::LAYOUT_TND, LayOutTypeEnum::LAYOUT_TND,
        static_cast<S1TemplateType>(A16C4_M64_PROFILE_M), S2TemplateType::Aligned128, DTemplateType::Aligned576,
        DTemplateType::Aligned512>;
#ifdef __DAV_C310_CUBE__
    using Cube = CB;
    using Vec = VD;
    using Decode = FDD;
#else
    using Cube = CD;
    using Vec = VB;
    using Decode = FD;
#endif
#if (__NPU_ARCH__ == 3510)
    using Kernel = std::conditional_t<SplitM, BaseApi::MixedQuantFlashMlaKernelA16C4SplitM32<Cube, Vec, Decode>,
                                      BaseApi::MixedQuantFlashMlaKernelA16C4InputPingpong<Cube, Vec, Decode>>;
#else
    using Kernel = BaseApi::MixedQuantFlashMlaKernelA16C4InputPingpong<Cube, Vec, Decode>;
#endif
    // The cube core reads tiling with paired scalar loads (cheap, keep the
    // whole-struct copy). The vector core lowers the same copy to a GM->UB MTE2
    // burst plus a ~1 us wait, so it reads the fields through a __gm__ pointer
    // instead (direct scalar GM loads, fields needed only once in Init).
#ifdef __DAV_C310_CUBE__
    GET_TILING_DATA(td, tiling);
    const MixedQuantFlashMlaTilingData* tilingPtr = &td;
#else
    const __gm__ MixedQuantFlashMlaTilingData* tilingPtr =
        reinterpret_cast<const __gm__ MixedQuantFlashMlaTilingData*>(tiling);
#endif
    // Metadata belongs to this execution profile, not merely this operator name.
    // Words [2]/[3] are one aligned pair; one 64-bit load replaces two
    // dependent scalar loads on every core.
    const uint64_t profile =
        *reinterpret_cast<const __gm__ uint64_t*>(metadata + QFMLA_HEAD_M_BASE_SIZE_INDEX * sizeof(uint32_t));
    const auto* header = reinterpret_cast<const __gm__ uint32_t*>(metadata);
    bool profileOk = static_cast<uint32_t>(profile) == qfmla_a16c4::kMRows &&
                     static_cast<uint32_t>(profile >> 32) == qfmla_a16c4::kKvTileRows &&
                     header[qfmla_a16c4::kVersionIndex] == qfmla_a16c4::kMetadataVersion;
    if constexpr (FiaM12) {
        profileOk = profileOk && header[qfmla_a16c4::kAicIndex] == tilingPtr->baseParams.coreNum;
    }
    const bool pairSchedule = header[qfmla_a16c4::kPairScheduleIndex] == qfmla_a16c4::kPairScheduleMagic;
#if (__NPU_ARCH__ == 3510)
    if constexpr (SplitM || FiaM12) {
        profileOk = profileOk && !pairSchedule;
    }
#else
    profileOk = profileOk && !pairSchedule;
#endif
    ASSERT_MSG(profileOk, "MixedQuantFlashMla A16C4: invalid metadata profile or version; regenerate metadata");
    if (!profileOk) {
        return;
    }
    Kernel op;
    if (!op.Init(query, key, nullptr, nullptr, blockTable, cacheSeqLens, cuSeqLensQ, sequsedQ, nullptr, metadata,
                 attnOut, softmaxLse, workspace, tilingPtr)) {
        return;
    }
#ifndef __DAV_C310_CUBE__
    op.vecFaBlock_.InitPrepare(key, kDescale, kRope, blockTable);
#endif
#if (__NPU_ARCH__ == 3510)
    if constexpr (!SplitM && !FiaM12) {
        if (pairSchedule) {
            op.ProcessPairSchedule();
            return;
        }
    }
#endif
    op.Process();
}

#include "arch35/mixed_quant_flash_mla_template_tiling_key.h"

template <uint8_t inOutLayoutType, uint16_t config, uint8_t quantMode, bool hasAttenMask, uint8_t KvLayoutType,
          bool isFd>
__global__ __aicore__ void mixed_quant_flash_mla(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* qDescale,
                                                 __gm__ uint8_t* kDescale, __gm__ uint8_t* blockTable,
                                                 __gm__ uint8_t* cacheSeqLens, __gm__ uint8_t* cuSeqLensQ,
                                                 __gm__ uint8_t* sequsedQ, __gm__ uint8_t* attnMask,
                                                 __gm__ uint8_t* metadata, __gm__ uint8_t* qRope, __gm__ uint8_t* kRope,
                                                 __gm__ uint8_t* attnOut, __gm__ uint8_t* softmaxLse,
                                                 __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(MixedQuantFlashMlaTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)qDescale;
    (void)attnMask;
    (void)qRope;
    if constexpr (quantMode == QFMLA_MLA_A16C4) {
        // A16C4: config==2 uses 64-row query tiles; arch35 uses this path
        // (L1/L0/UB sizes are identical), so the M32 fallback is gone.
        if constexpr (config == QFMLA_A16C4_CONFIG_M64) {
            mixed_quant_flash_mla_a16c4<false>(query, key, kDescale, blockTable, cacheSeqLens, cuSeqLensQ, sequsedQ,
                                               metadata, kRope, attnOut, softmaxLse, workspace, tiling);
        }
#if (__NPU_ARCH__ == 3510)
        else if constexpr (config == QFMLA_A16C4_CONFIG_FIA_M12) {
            mixed_quant_flash_mla_a16c4<false, true>(query, key, kDescale, blockTable, cacheSeqLens, cuSeqLensQ,
                                                     sequsedQ, metadata, kRope, attnOut, softmaxLse, workspace, tiling);
        } else if constexpr (config == QFMLA_A16C4_CONFIG_SPLIT_M32) {
            mixed_quant_flash_mla_a16c4<true>(query, key, kDescale, blockTable, cacheSeqLens, cuSeqLensQ, sequsedQ,
                                              metadata, kRope, attnOut, softmaxLse, workspace, tiling);
        }
#endif
    }
}
