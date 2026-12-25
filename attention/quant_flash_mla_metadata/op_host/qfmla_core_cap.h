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
// 调度/同步开销(实测约 0.9~1.0us)会显著超过它带来的收益, 故按"每核目标工作量"估算核数上限。
// 注意: metadata 算子必须使用本函数的同一个结果作为分核上限, 保证 usedCoreNum <= blockDim。
// 约束: 估算只允许裁掉没有任务的空闲核, 任何情况下都不能少于可并行任务数 —— 核数少于任务数
// 只会让每个核串行处理更多任务, 时长按倍数放大(实测 case 1103: 4 核 94.5us vs 16 核 51.4us)。
constexpr int64_t QFMLA_CORE_CAP_S2_BASE = 512;       // metadata 的 s2 内层切分粒度
constexpr int64_t QFMLA_CORE_CAP_WORK_PER_CORE = 256; // 每核目标工作量(单位: 行数 * s2Outer)
constexpr int64_t QFMLA_CORE_CAP_TASK_ROWS = 128;     // 单个并行任务的 q 行数上限(= s1 分片粒度 gMax)
constexpr uint32_t QFMLA_CORE_CAP_MIN_CORE = 4U;

inline uint32_t CalcQfmlaCoreCap(uint32_t aicNum, int64_t batch, int64_t s1Size, int64_t n1Size, int64_t kvStatic)
{
    if (aicNum == 0U || batch <= 0 || n1Size <= 0) {
        return aicNum;
    }
    // s1Size <= 0 表示 TND: 总 token 数 T 由 device 侧 cu_seqlens 决定, host 给不出上界,
    // 无法判断任务数, 此时不限制启动核数。
    if (s1Size <= 0) {
        return aicNum;
    }
    // 可并行任务数下限: 每个 (batch, s1 分片) 是一个任务, 单任务最多 QFMLA_CORE_CAP_TASK_ROWS 行。
    // 核数少于任务数时, 多出来的任务只能串行, 时长按倍数放大(实测 1103: 4 核 94.5us vs 16 核 51.4us),
    // 因此该值是不可再降低的硬下限。
    const int64_t rows = s1Size * n1Size;
    const int64_t taskNum = batch * ((rows + QFMLA_CORE_CAP_TASK_ROWS - 1) / QFMLA_CORE_CAP_TASK_ROWS);

    // kvStatic <= 0 表示 KV 长度由 device 侧 cache_seqlens 决定: 既不能放大工作量,
    // 也不能据此证明工作量小, 故只保留 MIN_CORE 保底, 由任务数下限兜住。
    int64_t cap = static_cast<int64_t>(QFMLA_CORE_CAP_MIN_CORE);
    if (kvStatic > 0) {
        const int64_t s2Outer = (kvStatic + QFMLA_CORE_CAP_S2_BASE - 1) / QFMLA_CORE_CAP_S2_BASE;
        const int64_t work = batch * s1Size * n1Size * s2Outer;
        cap = (work + QFMLA_CORE_CAP_WORK_PER_CORE - 1) / QFMLA_CORE_CAP_WORK_PER_CORE;
        if (cap < static_cast<int64_t>(QFMLA_CORE_CAP_MIN_CORE)) {
            cap = static_cast<int64_t>(QFMLA_CORE_CAP_MIN_CORE);
        }
    }
    if (cap < taskNum) {
        cap = taskNum;
    }
    if (cap > static_cast<int64_t>(aicNum)) {
        cap = static_cast<int64_t>(aicNum);
    }
    return static_cast<uint32_t>(cap);
}

} // namespace qfmla_arch22

#endif
