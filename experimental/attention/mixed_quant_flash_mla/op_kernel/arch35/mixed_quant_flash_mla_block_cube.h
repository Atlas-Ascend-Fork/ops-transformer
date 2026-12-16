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
 * \file mixed_quant_flash_mla_block_cube.h
 * \brief MixedQuantFlashMla cube block（复用 attention/quant_flash_mla 的 arch35 实现；
 *        Q/K 头维为 512 维 NoPE 与 64 维 RoPE 拼接的 576 维；静态张量编程，
 *        使用核内 Mutex 与 CrossCore 核间同步）
 */

#ifndef MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_FP8_H_
#define MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_FP8_H_

#include "quant_flash_mla_block_cube.h"

namespace BaseApi {

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 0, bool useDn = false,
          bool bmm2Write2Ub = true, bool splitD = false>
using MixedQuantFlashMlaBlockCubeFp8 =
    QuantFlashMlaBlockCubeFp8<INPUT_T, T, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType,
                              KvLayoutType, useDn, bmm2Write2Ub, splitD>;

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 0, bool useDn = false,
          bool bmm2Write2Ub = true, bool splitD = false>
using MixedQuantFlashMlaBlockCubeFp8Dummy =
    QuantFlashMlaBlockCubeFp8Dummy<INPUT_T, T, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType,
                                   KvLayoutType, useDn, bmm2Write2Ub, splitD>;

} // namespace BaseApi

#endif // MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_FP8_H_
