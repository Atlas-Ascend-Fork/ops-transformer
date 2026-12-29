/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_ARCH92_UT_REGISTER_H
#define MEGA_MOE_ARCH92_UT_REGISTER_H

#include "register/op_impl_registry.h"

// Host UT 只按算子名查找 Tiling，避免与 arch35 的 MegaMoe 注册互相覆盖。
#undef IMPL_OP_OPTILING
#define IMPL_OP_OPTILING(opType) IMPL_OP(opType##Arch92UT)

#endif
