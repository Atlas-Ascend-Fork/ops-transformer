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
 * \file causal_conv1d_backward_tiling_key.h
 * \brief TilingKey 模板参数定义（编译期模板分发，对齐正向 CausalConv1d）
 *
 * key 维度：仅 kernelWidth（与正向 widthKey 一致）——VF 侧 K 为编译期常量，
 * 调用点的 tap 展开宏按模板参数整体特化。
 * dtype 不进 key：构建按 op def 的 dtype 域各出一份二进制（float16/bfloat16），
 * kernel 入口直接用编译期宏 DTYPE_GRAD_Y 实例化模板（正向 DTYPE_X 同款）。
 * activation（silu/none）为运行期参数（整块分支，开销可忽略）。
 */

#ifndef __CAUSAL_CONV1D_BACKWARD_TILING_KEY_H__
#define __CAUSAL_CONV1D_BACKWARD_TILING_KEY_H__

#include "causal_conv1d_backward_tiling_data.h"
#include "ascendc/host_api/tiling/template_argument.h"

#define CAUSAL_CONV1D_BWD_TPL_WIDTH_2 2
#define CAUSAL_CONV1D_BWD_TPL_WIDTH_3 3
#define CAUSAL_CONV1D_BWD_TPL_WIDTH_4 4

ASCENDC_TPL_ARGS_DECL(CausalConv1dBackward,
                      ASCENDC_TPL_UINT_DECL(kernelWidthKey, 2, ASCENDC_TPL_UI_LIST, CAUSAL_CONV1D_BWD_TPL_WIDTH_2,
                                            CAUSAL_CONV1D_BWD_TPL_WIDTH_3, CAUSAL_CONV1D_BWD_TPL_WIDTH_4));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(kernelWidthKey, ASCENDC_TPL_UI_LIST,
                                                          CAUSAL_CONV1D_BWD_TPL_WIDTH_2, CAUSAL_CONV1D_BWD_TPL_WIDTH_3,
                                                          CAUSAL_CONV1D_BWD_TPL_WIDTH_4),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(CausalConv1dBackwardTilingData)));

#endif // __CAUSAL_CONV1D_BACKWARD_TILING_KEY_H__
