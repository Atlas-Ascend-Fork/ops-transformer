/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QFMLA_CORE_CAP_H
#define QFMLA_CORE_CAP_H

#include <cstdint>

namespace qfmla_arch22 {

// quant_flash_mla 在 metadata 模式下无法在 host 侧获知实际分核数(依赖 device 侧 cache_seqlens),
// 因此启动核数只能由静态信息估算。小规模 decode 场景下启动核数过多时, 每个额外 block 的
// 调度/同步开销(实测约 0.4~0.9us)会显著超过它带来的收益, 故按"每核目标工作量"估算核数上限。
// 注意: metadata 算子必须使用本函数的同一个结果作为分核上限, 保证 usedCoreNum <= blockDim。
constexpr int64_t QFMLA_CORE_CAP_S2_BASE = 512;       // metadata 的 s2 内层切分粒度
constexpr int64_t QFMLA_CORE_CAP_S1_FALLBACK = 32;    // TND 下 max_seqlen_q 被忽略, 固定用该值估计 s1
constexpr int64_t QFMLA_CORE_CAP_WORK_PER_CORE = 256; // 每核目标工作量(单位: 行数 * s2Outer)
constexpr uint32_t QFMLA_CORE_CAP_MIN_CORE = 4U;

inline uint32_t CalcQfmlaCoreCap(uint32_t aicNum, int64_t batch, int64_t s1Size, int64_t n1Size, int64_t kvStatic)
{
    if (aicNum == 0U || batch <= 0 || n1Size <= 0) {
        return aicNum;
    }
    int64_t s1 = (s1Size > 0) ? s1Size : QFMLA_CORE_CAP_S1_FALLBACK;
    int64_t s2Outer = (kvStatic > 0) ? ((kvStatic + QFMLA_CORE_CAP_S2_BASE - 1) / QFMLA_CORE_CAP_S2_BASE) : 1;
    int64_t work = batch * s1 * n1Size * s2Outer;
    int64_t cap = (work + QFMLA_CORE_CAP_WORK_PER_CORE - 1) / QFMLA_CORE_CAP_WORK_PER_CORE;
    if (cap < static_cast<int64_t>(QFMLA_CORE_CAP_MIN_CORE)) {
        cap = static_cast<int64_t>(QFMLA_CORE_CAP_MIN_CORE);
    }
    if (cap > static_cast<int64_t>(aicNum)) {
        cap = static_cast<int64_t>(aicNum);
    }
    return static_cast<uint32_t>(cap);
}

} // namespace qfmla_arch22

#endif
