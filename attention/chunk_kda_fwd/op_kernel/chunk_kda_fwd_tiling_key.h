/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#include "ascendc/host_api/tiling/template_argument.h"

#define CHUNK_KDA_FWD_CHUNK_64 64
#define CHUNK_KDA_FWD_CHUNK_128 128

namespace KdaForward {
constexpr uint32_t PAD_DIM = 128;
} // namespace KdaForward

ASCENDC_TPL_ARGS_DECL(ChunkKdaFwd, ASCENDC_TPL_UINT_DECL(CHUNK_SIZE, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,
                                                         CHUNK_KDA_FWD_CHUNK_64, CHUNK_KDA_FWD_CHUNK_128));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(CHUNK_SIZE, ASCENDC_TPL_UI_LIST, CHUNK_KDA_FWD_CHUNK_64,
                                                          CHUNK_KDA_FWD_CHUNK_128)));
