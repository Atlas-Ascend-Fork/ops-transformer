/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_TOKEN_QUANT_SCALE_HPP
#define MEGA_MOE_TOKEN_QUANT_SCALE_HPP

namespace MegaMoeImpl {
constexpr float INT8_QUANT_MAX = 127.0F;

struct TokenQuantScales {
    float quant;
    float dequant;
};

#ifdef __CCE__
__forceinline__[host, aicore]
#else
inline
#endif
    TokenQuantScales
    ComputeTokenQuantScales(float absMax)
{
    // Only zero rows need a finite fallback. A NaN maximum must propagate to the stored scale.
    const float quant = absMax <= 0.0F ? INT8_QUANT_MAX : INT8_QUANT_MAX / absMax;
    return {quant, 1.0F / quant};
}
} // namespace MegaMoeImpl

#endif // MEGA_MOE_TOKEN_QUANT_SCALE_HPP
