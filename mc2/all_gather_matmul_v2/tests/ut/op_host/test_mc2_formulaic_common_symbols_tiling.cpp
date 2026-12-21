/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ophost_*_ut.so 中 formulaic/comm 拟合符号为 hidden，UT exe 链不到。
// 全量链接时这些 .cpp 只能编进一个 TU；放在 op_host/ 而非 arch*/，保证 ascend910b(arch22)
// 与 ascend950(arch35) 以及多 SoC 同链时都能拿到符号，且不会重复编入。
// 各算子 formulaic UT 只 include 对应 .h + 算子自身 .cpp。
#include "../../../../common/op_host/op_tiling/hccl_performance.cpp"
#include "../../../../common/op_host/op_tiling/matmul_performance.cpp"
#include "../../../../common/op_host/op_tiling/hccl_formulaic_tiling.cpp"
#include "../../../../common/op_host/op_tiling/hccl_performance_arch35.cpp"
#include "../../../../common/op_host/op_tiling/mc2_fit_based_balance_tiling.cpp"
