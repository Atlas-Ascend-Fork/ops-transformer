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
 * \file mixed_quant_flash_mla_template_tiling_key.h
 * \brief MixedQuantFlashMla TilingKey定义（A16C4 伪量化：BF16 Q/输出、FP4 E2M1 KV、
 *        BF16 D32 scale——每 32 个 NoPE 通道一个 BF16 scale）
 */

#ifndef TEMPLATE_TILING_KEY_MIXED_QUANT_FLASH_MLA_H_
#define TEMPLATE_TILING_KEY_MIXED_QUANT_FLASH_MLA_H_

#include "ascendc/host_api/tiling/template_argument.h"
#include "mixed_quant_flash_mla_common_def.h"
#include "mixed_quant_flash_mla_tiling_data.h"

using namespace optiling;

#define QFMLA_A16C4_CONFIG_SPLIT_M32 3
#define QFMLA_A16C4_CONFIG_FIA_M12 4

ASCENDC_TPL_ARGS_DECL(MixedQuantFlashMla,
                      //    InOutLayoutType (8-bit)
                      //    0: InOutLayoutType_TND_TND（输入TND, 输出TND）
                      ASCENDC_TPL_UINT_DECL(InOutLayoutType, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 255),
                      //    Config (10-bit)
                      //    0: Config_S1Aligned64_S2Aligned256_DAligned576_DVAligned512
                      ASCENDC_TPL_UINT_DECL(Config, ASCENDC_TPL_10_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 1023),
                      //    QuantMode (5-bit)
                      //    A16C4: QFMLA_MLA_A16C4（BF16 Q/输出；FP4 E2M1 KV；
                      //           每 32 个 NoPE 通道一个 BF16 scale）
                      ASCENDC_TPL_UINT_DECL(QuantMode, ASCENDC_TPL_5_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 31),
                      //    HasAttenMask
                      //    false / true
                      ASCENDC_TPL_BOOL_DECL(HasAttenMask, false, true),
                      //    KvLayoutType (2-bit)
                      //    0: KvLayoutType_PA_BBND
                      //    1: KvLayoutType_PA_BNBD
                      ASCENDC_TPL_UINT_DECL(KvLayoutType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 3),
                      //    IsFd
                      //    false / true
                      ASCENDC_TPL_BOOL_DECL(IsFd, false, true));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, QFMLA_A16C4_CONFIG_M64,
                                              QFMLA_A16C4_CONFIG_FIA_M12),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFMLA_MLA_A16C4),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, false),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BNBD),
                         ASCENDC_TPL_BOOL_SEL(IsFd, true), ASCENDC_TPL_TILING_STRUCT_SEL(MixedQuantFlashMlaTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, QFMLA_A16C4_CONFIG_SPLIT_M32),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFMLA_MLA_A16C4),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, false),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BNBD),
                         ASCENDC_TPL_BOOL_SEL(IsFd, true),
                         ASCENDC_TPL_TILING_STRUCT_SEL(MixedQuantFlashMlaTilingData)));

#endif // TEMPLATE_TILING_KEY_MIXED_QUANT_FLASH_MLA_H_
