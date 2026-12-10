/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_attn_direct_p_softmax_tiling.h
 * \brief QuantFlashAttnDirectPSoftmax Tiling
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_HOST_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_TILING_H_
#define QFA_DIRECT_P_SOFTMAX_OP_HOST_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_TILING_H_

#include <cstdint>
#include <register/op_impl_registry.h>

#ifdef ASCENDC_OP_TEST
#define DIRECT_P_SOFTMAX_EXTERN_C extern "C"
#else
#define DIRECT_P_SOFTMAX_EXTERN_C
#endif

namespace optiling {

DIRECT_P_SOFTMAX_EXTERN_C ge::graphStatus TilingQuantFlashAttnDirectPSoftmax(gert::TilingContext* context);
DIRECT_P_SOFTMAX_EXTERN_C ge::graphStatus TilingPrepareForQuantFlashAttnDirectPSoftmax(
    gert::TilingParseContext* context);

} // namespace optiling

#endif // QFA_DIRECT_P_SOFTMAX_OP_HOST_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_TILING_H_
