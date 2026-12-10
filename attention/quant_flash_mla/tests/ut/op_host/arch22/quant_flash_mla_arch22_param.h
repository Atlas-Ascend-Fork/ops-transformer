/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_FLASH_MLA_ARCH22_PARAM_H
#define QUANT_FLASH_MLA_ARCH22_PARAM_H

#include "../quant_flash_mla_param.h"

namespace QuantFlashMlaUT {

// arch22(DAV_2201 / Ascend910B) int8 全量化场景: 相比其他芯片额外支持 q_rope / k_rope 分离输入,
// 故在共享 param 基础上追加这两个输入, 仅用于 arch22 测试, 不影响其它芯片的执行路径.
struct QuantFlashMlaArch22TilingUtParam : public QuantFlashMlaTilingUtParam {
    gert::TilingContextPara::TensorDescription q_rope = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription k_rope = TD_DEFAULT;

    QuantFlashMlaArch22TilingUtParam(const csv_map& csvMap)
        : QuantFlashMlaTilingUtParam(csvMap)
    {
        // 输入顺序与 quant_flash_mla_def.cpp 中 Input() 注册顺序保持一致: q_rope(10), k_rope(11)
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "q_rope_shape", "q_rope_dtype", "q_rope_format", this->q_rope));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "k_rope_shape", "k_rope_dtype", "k_rope_format", this->k_rope));
    }
};

} // namespace QuantFlashMlaUT

#endif // QUANT_FLASH_MLA_ARCH22_PARAM_H
