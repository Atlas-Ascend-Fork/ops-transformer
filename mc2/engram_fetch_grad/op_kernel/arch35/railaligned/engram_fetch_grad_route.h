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
 * \file engram_fetch_grad_route.h
 * \brief 兼容转发头（旧路径）。分轨路由契约常量与纯函数已迁至 mc2/common/moe/op_kernel/moe_engram_rail_route.h，
 *        train/grad kernel、host tiling 与 UT 共用一份定义。本头仅保证旧的 include 路径仍可编译，
 *        新代码请直接 include engram_rail_route.h。
 */

#ifndef ENGRAM_FETCH_GRAD_ROUTE_H
#define ENGRAM_FETCH_GRAD_ROUTE_H

#include "../../../../common/moe/op_kernel/moe_engram_rail_route.h"

#endif // ENGRAM_FETCH_GRAD_ROUTE_H
