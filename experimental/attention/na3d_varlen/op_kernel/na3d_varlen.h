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
 * \file na3d_varlen.h
 * \brief Na3dVarlen kernel 公共头（窗口语义与输入输出布局说明）
 *
 * Ascend C kernel for packed variable-length 3D Neighborhood Attention
 * (Na3dVarlen) forward pass.
 *
 * Input / output layout: [N_total, Heads, Dim] (fp16 / bf16), samples packed
 * head-to-tail along dim 0.
 *
 * Each packed sample is an independent 3D grid.  For every query token the
 * neighborhood is the Cartesian product of the per-axis windows of that
 * sample, using the *effective* kernel ``k_eff = min(k_axis, L_axis)``:
 *
 *   - non-causal axis (clamp-center): exactly ``k_eff`` in-bounds neighbors,
 *     window shifted inward at the borders; when ``k_axis >= L`` this is the
 *     full sample axis [0, L-1].
 *   - causal axis (query-anchored): ``[max(q - (k_eff - 1), 0), q]``; the
 *     left-edge shortfall is excluded (equivalent to masking it with -inf).
 *
 * The per-sample grids and cumulative token starts are carried in TilingData
 * (bounded by NA3D_VARLEN_MAX_SAMPLES, validated on the host).
 *
 * The kernel implements the fused CV path: cube+vector mix kernel over
 * MIX_AIC_1_2 (KFC Matmul client) implementing
 * gather -> mm1 (q @ k^T) -> softmax -> mm2 (p @ v).
 * Launches as KERNEL_TYPE_MIX_AIC_1_2.
 */

#ifndef NA3D_VARLEN_H
#define NA3D_VARLEN_H

#include "kernel_operator.h"
#include "na3d_varlen_tiling_data.h"

#endif // NA3D_VARLEN_H
