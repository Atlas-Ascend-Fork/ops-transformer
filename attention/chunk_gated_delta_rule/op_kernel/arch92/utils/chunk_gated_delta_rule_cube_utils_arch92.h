/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <type_traits>
#include "../../arch35/utils/chunk_gated_delta_rule_cube_utils.h"
#include "chunk_gated_delta_rule_utils_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {

using namespace AscendC;

// GM/L1/L0 搬运与 MMAD 不区分核配比；L0C -> UB 不能沿用 A5 的双 AIV 路由。
using ChunkGatedDeltaRule::CopyGmToL1;
using ChunkGatedDeltaRule::CopyL1ToL0;
using ChunkGatedDeltaRule::CopyRowsL1ToL0A;
using ChunkGatedDeltaRule::Mmad;
using ChunkGatedDeltaRule::CopyTileL0CToL1;
using ChunkGatedDeltaRule::CopyRowsL0CToGm;

// MTE1：L1 NZ [rows,cols] -> L0B 中 [rows,dstFullCols] 的一段列。
// B 的 ifTranspose=true 既转置每个16x16 fractal，也交换 fractal 轴顺序：
// 目标按 (K/16,N/16) 排列，所以同一个 K fractal 中的下一列段只跳 dstColStart*16 个元素；
// 不能把第二矩阵直接放到第一个紧凑矩阵的末尾。两次调用共享总 N 的 dstStride。
__aicore__ inline void CopyColumnsL1ToL0B(LocalTensor<bfloat16_t> l0b, LocalTensor<bfloat16_t> l1, uint32_t rows,
                                          uint32_t cols, uint32_t srcFullRows, uint32_t dstFullCols,
                                          uint32_t dstColStart)
{
    LoadData2DParamsV2 params{};
    params.mStartPosition = 0;
    params.kStartPosition = 0;
    params.mStep = CeilAlign(rows, MM_BLOCK_CUBE) / MM_BLOCK_CUBE;
    params.kStep = CeilAlign(cols, MM_NZ_FRACTAL) / MM_NZ_FRACTAL;
    params.srcStride = CeilAlign(srcFullRows, MM_BLOCK_CUBE) / MM_BLOCK_CUBE;
    params.dstStride = CeilAlign(dstFullCols, MM_NZ_FRACTAL) / MM_NZ_FRACTAL;
    params.ifTranspose = true;
    LoadData(l0b[dstColStart * MM_BLOCK_CUBE], l1, params);
}

template <typename outputType>
__aicore__ inline void CopyResultRowsL0CToUb(LocalTensor<outputType> dst, LocalTensor<float> src, uint32_t rows,
                                             uint32_t cols)
{
    static_assert(std::is_same_v<outputType, float> || std::is_same_v<outputType, bfloat16_t>,
                  "arch92 FIX UB output must preserve the FP32/BF16 state interface");
    // Gram:[128,64] -> [KKT;QKT]；状态积:[valueTileRows,128] -> 本核组唯一 AIV 的 UB。
    // rows 已是本任务的行数，绝不能再套用 A5 的 rows/2 或第二个 subBlockId。
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> copy{};
    copy.nSize = cols;
    copy.mSize = rows;
    copy.srcStride = CeilAlign(rows, MM_BLOCK_CUBE);
    copy.dstStride = cols;
    copy.quantPre = std::is_same_v<outputType, float> ? QuantMode_t::NoQuant : QuantMode_t::F322BF16;
    copy.dualDstCtl = 0;
    copy.params.ndNum = 1;
    copy.params.srcNdStride = 0;
    copy.params.dstNdStride = 0;
    copy.subBlockId = 0;
    Fixpipe<outputType, float, ChunkGatedDeltaRule::CGDR_CFG_ROW_MAJOR_UB>(dst, src, copy);
}

} // namespace ChunkGatedDeltaRuleArch92
