/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_APT_TILING_KEY_H
#define RECURRENT_GATED_DELTA_RULE_APT_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// Shared by the arch35 and arch92 kernels. Host tiling emits 0 for BF16 state and 1 for FP32 state.
ASCENDC_TPL_ARGS_DECL(RecurrentGatedDeltaRule, ASCENDC_TPL_BOOL_DECL(STATE_IS_FP32, 0, 1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                                     ASCENDC_TPL_BOOL_SEL(STATE_IS_FP32, 0, 1)));

#endif // RECURRENT_GATED_DELTA_RULE_APT_TILING_KEY_H
