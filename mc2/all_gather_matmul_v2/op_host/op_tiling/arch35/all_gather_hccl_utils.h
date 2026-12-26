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
 * \file all_gather_hccl_utils.h
 * \brief HCCL limit adjustment utilities for all_gather_matmul_v2 (arch35)
 */

#ifndef ALL_GATHER_HCCL_UTILS_H
#define ALL_GATHER_HCCL_UTILS_H

#include <cstdint>
#include <string>
#include "op_host/op_tiling/mc2_formulaic_tiling_datatype.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"

namespace optiling {

// CCU 通信硬约束: per-pair 单轮 AG ≤ 256MB(与卡数无关); 候选粒度公式与容量预检共用
constexpr uint64_t HCCL_MEM_LIMIT = 268435456; // 256MB
constexpr uint64_t HCCL_MAX_TOTAL_TILES = 62; // 总通信次数上限63, tile+tail最大62, 1个保留给x1Scale通信的情况

constexpr uint64_t AICPU_TARGET_TILE_CNT = 4; // AICPU 目标 tile 数

// CCU 候选粒度表(256 对齐), 容量预检与超限重切共用
constexpr uint64_t CCU_TILE_M_CANDIDATES[] = {16384, 8192, 4096, 2048, 1024, 512, 256};
constexpr uint64_t CCU_TILE_M_ALIGN_LEN = 256;

// per-pair 单轮最大行数 = 256MB / rowBytes 向下 256 对齐; rowBytes 为 0 或超 1MB 时返回 0
inline uint64_t CalcCcuMaxRoundRows(uint64_t rowBytes)
{
    if (rowBytes == 0) {
        return 0;
    }
    uint64_t maxRows = HCCL_MEM_LIMIT / rowBytes;
    return (maxRows < CCU_TILE_M_ALIGN_LEN) ? 0 : maxRows / CCU_TILE_M_ALIGN_LEN * CCU_TILE_M_ALIGN_LEN;
}

// 重切候选块长: 从大到小取首个 ≤ maxRoundRows 的候选; 全超限向下 256 对齐兜底(可能为 0, 调用方须判空)
inline uint64_t SelectCcuCandidateTileM(uint64_t maxRoundRows)
{
    for (const uint64_t candidate : CCU_TILE_M_CANDIDATES) {
        if (candidate <= maxRoundRows) {
            return candidate;
        }
    }
    return maxRoundRows / CCU_TILE_M_ALIGN_LEN * CCU_TILE_M_ALIGN_LEN;
}

// 首轮掩盖档位帽: 16P 及以上融合态首轮 AG 速率约为串行线性份额的 1.5~2.4 倍(实测标定),
// tileM=16384 掩盖余量不足(16P mxfp8 暴露~4.4ms), 降档 4096; 8P 及以下 a1 远小于本卡计算窗口, 不降档
constexpr uint64_t CCU_MASKING_CAP_RANK_DIM = 16;
constexpr uint64_t CCU_MASKING_CAP_TILE_M = 4096;

inline uint64_t CalcMaskingCapTileM(uint64_t rankDim)
{
    return (rankDim >= CCU_MASKING_CAP_RANK_DIM) ? CCU_MASKING_CAP_TILE_M : UINT64_MAX;
}

struct CommSizeInfo {
    uint64_t kValue;
    uint64_t dtypeSize;
    uint64_t rankDim; // 通信域卡数
};

/* *
 * CCU mode constraints: comm attempts limited to HCCL_MAX_TOTAL_TILES, and per-pair
 * single-round transfer (tileM * k * dtypeSize, independent of rankDim) <= 256MB.
 * AICPU mode has no max comm volume limit, so only CCU mode is pre-intercepted here.
 */
ge::graphStatus CheckHCCLSize(const mc2tiling::TilingArgs& args, const char* commMode, const std::string& opName);

void ApplyTileSplit(CutResult& cutRes, uint64_t mValue, uint64_t tileM, const CommSizeInfo& commSize,
                    const std::string& opName);

// 失败透传约定: 无法给出满足约束的切分时置 cutRes.totalTileCnt = 0(合法切分恒 ≥ 1),
// DoSplitMTiling 据此拒绝本次 tiling, 不返回带病切分
void AdjustCutResultForCCU(CutResult& cutRes, uint64_t mValue, const CommSizeInfo& commSize, const std::string& opName);

void AdjustCutResultForAICPU(CutResult& cutRes, uint64_t mValue, uint64_t baseM, const std::string& opName);
} // namespace optiling

#endif // ALL_GATHER_HCCL_UTILS_H
