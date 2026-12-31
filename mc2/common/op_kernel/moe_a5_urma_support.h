/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MC2_MOE_A5_URMA_SUPPORT_H
#define MC2_MOE_A5_URMA_SUPPORT_H

// 两个算子共用同一编译条件，避免 Host 选择当前算子包未编译的 URMA 模板。
#if __has_include("version/asc_devkit_version.h") && __has_include("version/hcomm_version.h")
#include "version/asc_devkit_version.h"
#include "version/hcomm_version.h"
#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)
#define MC2_MOE_A5_URMA_SUPPORTED 1
#endif
#endif
#ifndef MC2_MOE_A5_URMA_SUPPORTED
#define MC2_MOE_A5_URMA_SUPPORTED 0
#endif

#endif // MC2_MOE_A5_URMA_SUPPORT_H
