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
 * \file chunk_gated_delta_rule_utils_arch92.h
 * \brief Common constants and alignment helpers for chunk_gated_delta_rule kernels
 */

#pragma once

#include "../../arch35/utils/chunk_gated_delta_rule_utils_arch35.h"

namespace ChunkGatedDeltaRuleArch92 {
// Only NZ addressing and DMA block size are shared; task ratios and events are not.
using ChunkGatedDeltaRule::BLOCK_SIZE;
using ChunkGatedDeltaRule::CeilAlign;
using ChunkGatedDeltaRule::GetZnOffset;
using ChunkGatedDeltaRule::MM_BLOCK_CUBE;
using ChunkGatedDeltaRule::MM_NZ_FRACTAL;
} // namespace ChunkGatedDeltaRuleArch92
