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
 * \file flash_attn_config_def_arch92.h
 * \brief FlashAttn arch92 configuration definitions.
 */

#ifndef FLASH_ATTN_CONFIG_DEF_ARCH92_H_
#define FLASH_ATTN_CONFIG_DEF_ARCH92_H_

#include <cstdint>
#include "../utils/flash_attn_common_def.h"

// A6: keep host config indices and instantiate only combinations used by this architecture.
// config=0 reserved; ND uses 1/2/4/5/6/11, old DN(templateId=2) uses 1/3,
// arch92 DN unmerged(templateId=3) uses 7/8/9, D192 dedicated(templateId=4) uses 10.
// Fields: S1/S2/D/DV/originalDV, UB mm1/mm2/vec1/mask, L1 P/Q/KV, preloadN,
//         baseM/baseS2/baseD/baseDv (default to S1/S2/D/DV).
static constexpr ConfigParams ConfigValue[] = {
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned128, inferDTemplateType::Aligned64,
     inferDTemplateType::Aligned64, inferDTemplateType::Aligned64, 2, 1, 2, 1, 3, 2, 4, 2}, // config=0
    {inferS1TemplateType::Aligned64, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned64,
     inferDTemplateType::Aligned64, inferDTemplateType::Aligned64, 2, 2, 2, 2, 3, 2, 4, 2}, // config=1
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned128, inferDTemplateType::Aligned128,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned128, 2, 1, 2, 2, 3, 2, 4, 2}, // config=2
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned128,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned128, 1, 1, 1, 1, 3, 2, 4, 2}, // config=3
    // config=4: MM1 (M, S2, D) and MM2 (M, Dv, S2) both use 64 x 128 x 128.
    // Two P groups, each with two 64 x 256 NZ buffers. MM2 shares the three MM1 CV slots.
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned256,
     inferDTemplateType::Aligned256, inferDTemplateType::Aligned256, 3, 0, 1, 1, 4, 2, 4, 1, 64, 128, 128, 128},
    {inferS1TemplateType::Aligned64, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned256,
     inferDTemplateType::Aligned256, inferDTemplateType::Aligned256, 2, 1, 2, 2, 3, 2, 4, 2, 64, 128, 128,
     128}, // config=5: BAND, four 128-row KV slots
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned128, inferDTemplateType::Aligned192,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned128, 2, 1, 2, 2, 3, 2, 4, 2, 128, 128, 96,
     128}, // config=6: ND (M=128, S2=128, D=192, DV=128)
    // templateId=3: arch92 DN unmerged Q-block task (2 x s1=64)：D64 S2 base=384，D72/D128 S2 base=256。
    // D72 的模板宽度取 128，originalDV 保留真实 72（输出行距按 ROW_PAD 处理）。
    // templateId=4: D192/DV128 专用模板，config=10（D=192、DV=128、KV 2 槽）。
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned384, inferDTemplateType::Aligned64,
     inferDTemplateType::Aligned64, inferDTemplateType::Aligned64, 2, 2, 2, 0, 6, 2, 4, 2}, // config=7 D64
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned128,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned72, 2, 2, 2, 0, 6, 2, 4, 2}, // config=8 D72
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned128,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned128, 2, 2, 2, 0, 6, 2, 4, 2}, // config=9 D128
    {inferS1TemplateType::Aligned128, inferS2TemplateType::Aligned256, inferDTemplateType::Aligned192,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned128, 2, 2, 2, 0, 6, 2, 2, 2}, // config=10 D192/DV128
    // ND D72: 模板宽 D=DV=128、originalDV=72（M=64, S2=128）
    {inferS1TemplateType::Aligned64, inferS2TemplateType::Aligned128, inferDTemplateType::Aligned128,
     inferDTemplateType::Aligned128, inferDTemplateType::Aligned72, 2, 1, 2, 2, 3, 2, 4, 2}, // config=11 ND D72
};

#endif // FLASH_ATTN_CONFIG_DEF_ARCH92_H_
