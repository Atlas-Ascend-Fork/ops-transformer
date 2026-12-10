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
// Direct-probe-only binary sink. Registered builds use the native printf sink.
// It changes no checks or numerical operations; only diagnostic transport.
#ifndef CRA_STAGE_DEBUG_CAPTURE
#define CRA_STAGE_DEBUG_CAPTURE 0
#endif
namespace CraStageCapture {
constexpr uint64_t Magic = 0x4352414453544745ULL;
constexpr uint32_t Words = 16U;
constexpr uint32_t RecordsPerRail = 66U; // BEGIN, at most 64 first-bad rows, END
} // namespace CraStageCapture
