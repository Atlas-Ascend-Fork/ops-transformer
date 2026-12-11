/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QFMLA_METADATA_ARCH22_LAYOUT_H
#define QFMLA_METADATA_ARCH22_LAYOUT_H

#include <cstdint>

namespace qfmla_arch22 {

// metadata 仅承载依赖 device 侧数据的调度结果(runtime 分核产物).
// 静态 tiling 参数统一由 host tiling 下发; AICPU 固化的特定场景常量(如 blockSize=128)
// 直接在 kernel 内写死, 均不再经 metadata 传递.
// 记录区起点需 32B 对齐, 故头部占位 16 个字(有效字段 13 个, 3 个字为 padding).
constexpr uint32_t ARCH22_HEAD_SIZE = 16U;

enum Arch22HeadIndex : uint32_t {
    ARCH22_HEAD_BALANCE_MODE = 0U,
    ARCH22_HEAD_SPLIT_KV_FLAG = 1U,
    ARCH22_HEAD_KV_SPLIT_PART = 2U,
    ARCH22_HEAD_FD_MODE = 3U,
    ARCH22_HEAD_S_INNER_SIZE = 4U,
    ARCH22_HEAD_USED_CORE_NUM = 5U,
    ARCH22_HEAD_Q_SEQ_SIZE = 6U,
    ARCH22_HEAD_T_SEQ_SIZE = 7U,
    ARCH22_HEAD_S_INNER_LOOP_SIZE = 8U,
    ARCH22_HEAD_TND_FD_CORE_ARR_LEN = 9U,
    ARCH22_HEAD_USED_VEC_NUM_FD = 10U,
    ARCH22_HEAD_FD_RECORD_NUM = 11U,
    ARCH22_HEAD_FA_RECORD_NUM = 12U,
};

constexpr uint32_t ARCH22_FA_RECORD_SIZE = 8U;

enum Arch22FaIndex : uint32_t {
    ARCH22_FA_S_IDX_START = 0U,
    ARCH22_FA_S_IDX_END = 1U,
    ARCH22_FA_B_END = 2U,
    ARCH22_FA_S1_OUTER_END = 3U,
    ARCH22_FA_S2_END = 4U,
    ARCH22_FA_START_KV_SPLIT_POS = 5U,
    ARCH22_FA_RESERVED0 = 6U,
    ARCH22_FA_RESERVED1 = 7U,
};

constexpr uint32_t ARCH22_FD_RECORD_SIZE = 8U;

enum Arch22FdIndex : uint32_t {
    ARCH22_FD_B_IDX = 0U,
    ARCH22_FD_S1_IDX = 1U,
    ARCH22_FD_KV_SPLIT_NUM = 2U,
    ARCH22_FD_S1_SPLIT_NUM = 3U,
    ARCH22_FD_S1_LAST_PART_SIZE = 4U,
    ARCH22_FD_S1_IDX_END = 5U,
    ARCH22_FD_S1_IDX_END_SPLIT = 6U,
    ARCH22_FD_WORKSPACE_IDX = 7U,
};

constexpr uint32_t ARCH22_MAX_FA_RECORDS = 64U;
constexpr uint32_t ARCH22_MAX_FD_RECORDS = 64U;

inline constexpr uint32_t GetArch22RequiredSize(uint32_t faRecords, uint32_t fdRecords)
{
    return ARCH22_HEAD_SIZE + faRecords * ARCH22_FA_RECORD_SIZE + fdRecords * ARCH22_FD_RECORD_SIZE;
}

inline constexpr uint32_t GetArch22RequiredSizeMax()
{
    return GetArch22RequiredSize(ARCH22_MAX_FA_RECORDS, ARCH22_MAX_FD_RECORDS);
}

} // namespace qfmla_arch22

#endif
